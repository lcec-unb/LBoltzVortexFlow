# gpu/simulacao_gpu.py
# Orquestrador da simulação em GPU: espelha main.py:run_simulation, mas todos
# os campos residem na GPU durante o loop inteiro. Cópias device->host só
# acontecem nos checkpoints VTK e na finalização. Diagnóstico de massa é uma
# redução na própria GPU (soma_gpu), sem transferir o campo rho.
import os
import time
import numpy as np
from numba import cuda
from tqdm import tqdm

from initialization.initialization import initialize_fields
from post_process import post_process
from gpu.kernels_gpu import (
    calcula_chi, soma_dispositivo,
    cahn_hilliard_substep_gpu, solve_poisson_magnetic_gpu, lbm_step_gpu,
)


# Epsilon de máquina do float32 (erro relativo de representação; rho ~ 1.0)
_EPS_F32 = float(np.finfo(np.float32).eps)


def _avisos_float32(params):
    """Avisos de risco de precisão quando GPU_PRECISION=float32, anexados a
    integridade_numerica.alertas_identificados do relatorio_execucao.json.
    Bandas medidas em gpu/valida_gpu.py (testes 4-5) e no estudo de tendência
    de 2026-07-14: erro de u satura em ~0.1-0.3% de U_INLET; deriva de massa
    ~1e-5; phi difere como leve deslocamento de fase da interface."""
    avisos = [
        "AVISO float32: precisão simples ativa. Erro de velocidade ~0.1-0.3% de "
        "U_INLET (satura, não cresce) e deriva de massa ~1e-5: interprete o "
        "diagnóstico de conservação de massa com essa tolerância. Para "
        "resultados de referência, rode com GPU_PRECISION=float64."
    ]

    # 1. Regime linear (LSA): o ajuste A(t)=A0*e^(st) mede perturbações
    # minúsculas; o ruído do f32 pode contaminar a taxa s.
    if params["mode_m"] >= 1 and params["amplitude"] < 5.0 * params["INTERFACE_WIDTH"]:
        avisos.append(
            f"AVISO float32: amplitude inicial pequena ({params['amplitude']:.1f} l.u. "
            f"< 5x INTERFACE_WIDTH) sugere validação LSA em regime linear — o ruído de "
            "precisão simples pode contaminar o ajuste da taxa de crescimento s. "
            "Recomendado GPU_PRECISION=float64 neste tipo de caso."
        )

    # 2. Resolução do gradiente de Darcy: dp/dx por célula comparado ao
    # epsilon do float32 em rho~1. Abaixo de ~10 eps a rampa de pressão é
    # representada com poucos dígitos por célula.
    nu_min = (min(params["TAU_IN"], params["TAU_OUT"]) - 0.5) / 3.0
    dpdx = 3.0 * (nu_min / params["K_0"]) * params["U_INLET"]
    n_eps = dpdx / _EPS_F32
    if n_eps < 10.0:
        avisos.append(
            f"AVISO float32: gradiente de Darcy por célula (drho/dx={dpdx:.2e}) é de "
            f"apenas ~{n_eps:.1f}x o epsilon do float32 — a rampa de pressão fica no "
            "limite de representação da precisão simples. Validado como utilizável "
            "para dinâmica não-linear, mas medições quantitativas de pressão/K "
            "(ex.: validate_darcy_flow) devem usar GPU_PRECISION=float64."
        )

    # 3. Young-Laplace: o salto de pressão medido é Delta_p = sigma/R ~ 1e-6,
    # poucas dezenas de eps do f32 em rho~1.
    if params["mode_m"] == -1:
        avisos.append(
            "AVISO float32: validação de Young-Laplace mede Delta_p = sigma/R da "
            "ordem de 1e-6 (dezenas de epsilon do float32 em rho~1). Use "
            "GPU_PRECISION=float64 para medir sigma_num."
        )

    return avisos


# ═══════════════════════════════════════════════════════════════════
#  CHECKPOINT / RETOMADA
# ═══════════════════════════════════════════════════════════════════
# Runs longos (36h em NY=4096) não sobrevivem a desligamento/queda de energia
# sem isto. Ativar com "CHECKPOINT_STEPS": N no casos.json (0/ausente = off).
#
# ESTADO MÍNIMO para retomar exatamente do topo do passo t:
#   f_in    — distribuições LBM (o estado de verdade da hidrodinâmica)
#   phi_in  — campo de fase
#   psi     — potencial magnético (evita repetir a pré-convergência do SOR)
#   u_x,u_y — NÃO são redundantes: o Cahn-Hilliard do passo t advecta com o u
#             calculado pelo LBM no passo t-1, então eles atravessam a fronteira
#             do passo e fazem parte do estado.
# NÃO precisam ser salvos: rho (saída do LBM), chi/Fx/Fy/mu (recomputados no
# passo), K_field (estático, regerado deterministicamente pela inicialização).
_CKPT_DIR = "_checkpoints"


def _caminho_checkpoint(id_caso):
    return os.path.join(_CKPT_DIR, f"{id_caso}.npz")


def _salva_checkpoint(caminho, t_prox, base_dir, tempo_acum, mass_history,
                      d_f_in, d_phi_in, d_psi, d_ux, d_uy):
    """Escreve em .tmp e renomeia: os.replace é atômico, então uma queda de
    energia no meio da escrita preserva o checkpoint anterior íntegro."""
    os.makedirs(os.path.dirname(caminho) or ".", exist_ok=True)
    tmp = caminho + ".tmp"
    # Handle explícito: np.savez ACRESCENTA '.npz' a nomes que não terminam
    # nisso, o que quebraria o os.replace abaixo.
    with open(tmp, "wb") as fh:
        np.savez(fh,
                 t_prox=t_prox, base_dir=base_dir, tempo_acum=tempo_acum,
                 mass_history=mass_history[:t_prox],
                 f_in=d_f_in.copy_to_host(), phi_in=d_phi_in.copy_to_host(),
                 psi=d_psi.copy_to_host(),
                 ux=d_ux.copy_to_host(), uy=d_uy.copy_to_host())
    os.replace(tmp, caminho)


def _carrega_checkpoint(caminho):
    d = np.load(caminho, allow_pickle=False)
    return dict(t_prox=int(d["t_prox"]), base_dir=str(d["base_dir"]),
                tempo_acum=float(d["tempo_acum"]), mass_history=d["mass_history"],
                f_in=d["f_in"], phi_in=d["phi_in"], psi=d["psi"],
                ux=d["ux"], uy=d["uy"])


def run_simulation_gpu(params):
    """
    Mesma física e mesmo pipeline de main.py:run_simulation
    (Magnetismo -> Cahn-Hilliard -> LBM -> diagnóstico -> VTK),
    executados em CUDA. Única diferença algorítmica: o SOR do Poisson
    é red-black (ver gpu/kernels_gpu.py).

    Retoma automaticamente de _checkpoints/<id_caso>.npz se ele existir.
    """
    start_time = time.time()

    sigma = params["SIGMA"]
    int_width = params["INTERFACE_WIDTH"]
    params["BETA"] = (3.0 * sigma) / (8.0 * int_width)
    params["KAPPA"] = (3.0 * sigma * int_width) / 4.0
    params["DT_CH"] = 1.0 / params["CH_SUBSTEPS"] if params["CH_SUBSTEPS"] > 0 else 0

    is_periodic = (params["mode_m"] == -1)

    # --- Checkpoint: retoma se houver estado salvo deste caso ---
    ckpt_cada = int(params.get("CHECKPOINT_STEPS", 0) or 0)
    ckpt_path = _caminho_checkpoint(params["id_caso"])
    ck = _carrega_checkpoint(ckpt_path) if os.path.exists(ckpt_path) else None
    if ck is not None:
        # Reusa o MESMO diretório de saída p/ os VTK continuarem a série.
        base_dir = ck["base_dir"]
        t_ini, tempo_acum = ck["t_prox"], ck["tempo_acum"]
        print(f"[checkpoint] Retomando '{params['id_caso']}' do passo {t_ini} "
              f"({tempo_acum/3600:.1f}h ja acumuladas) em {base_dir}")
    else:
        base_dir = post_process.setup_output_dir(params["id_caso"])
        t_ini, tempo_acum = 0, 0.0

    # --- Inicialização no host (reusa o kernel CPU) e subida para o device ---
    (f_a, f_b), (phi_a, phi_b), psi, rho, u_x, u_y, K_field, (Fx, Fy, mu_buffer) = \
        initialize_fields(params)

    # Precisão dos campos na GPU: "float64" (padrão, seguro) ou "float32"
    # (2-4x mais rápido na GeForce, mas VALIDAR antes em runs de LSA — o
    # gradiente de Darcy por célula fica a poucos epsilons do f32).
    real = np.float32 if params.get("GPU_PRECISION", "float64") == "float32" else np.float64
    params["GPU_PRECISION"] = "float32" if real is np.float32 else "float64"

    # Avisos de precisão: impressos no console e anexados ao relatorio_execucao
    avisos_precisao = _avisos_float32(params) if real is np.float32 else []
    for aviso in avisos_precisao:
        print(f"[!] {aviso}")

    # Layout SoA para a GPU: f[y,x,i] -> f[i,y,x]
    d_f_in = cuda.to_device(np.moveaxis(f_a, 2, 0).astype(real, order='C'))
    d_f_out = cuda.to_device(np.moveaxis(f_b, 2, 0).astype(real, order='C'))
    d_phi_in = cuda.to_device(phi_a.astype(real))
    d_phi_out = cuda.to_device(phi_b.astype(real))
    d_psi = cuda.to_device(psi.astype(real))
    d_rho = cuda.to_device(rho.astype(real))
    d_ux = cuda.to_device(u_x.astype(real))
    d_uy = cuda.to_device(u_y.astype(real))
    d_K = cuda.to_device(K_field.astype(real))
    d_Fx = cuda.to_device(Fx.astype(real))
    d_Fy = cuda.to_device(Fy.astype(real))
    d_mu = cuda.to_device(mu_buffer.astype(real))
    d_chi = cuda.to_device(np.zeros(phi_a.shape, dtype=real))
    d_buf_massa = cuda.device_array(1, dtype=np.float64)

    # Retomada: sobrescreve os campos recém-inicializados pelo estado salvo.
    if ck is not None:
        d_f_in = cuda.to_device(np.ascontiguousarray(ck["f_in"], dtype=real))
        d_phi_in = cuda.to_device(np.ascontiguousarray(ck["phi_in"], dtype=real))
        d_psi = cuda.to_device(np.ascontiguousarray(ck["psi"], dtype=real))
        d_ux = cuda.to_device(np.ascontiguousarray(ck["ux"], dtype=real))
        d_uy = cuda.to_device(np.ascontiguousarray(ck["uy"], dtype=real))

    ny, nx = phi_a.shape

    max_iter = params["MAX_ITER"]
    snapshot_steps = params["SNAPSHOT_STEPS"]
    checkpoints = set(np.linspace(0, max_iter - 1, snapshot_steps, dtype=int).tolist())

    mass_history = np.zeros(max_iter, dtype=np.float64)
    time_steps = np.arange(max_iter)
    if ck is not None:
        mass_history[:len(ck["mass_history"])] = ck["mass_history"]

    # Campo de fundo (host arrays float64 p/ export; copia dtype-real no device
    # p/ os kernels). Uniforme = array constante; ima real = campo_ima.
    if params.get("CAMPO_IMA", False):
        from Magnetismo.campo_ima import campo_ima
        Hx_fundo, Hy_fundo = campo_ima(params)
    else:
        angle_rad = np.radians(params["H_ANGLE"])
        Hx_fundo = np.full((ny, nx), params["H0"] * np.cos(angle_rad), dtype=np.float64)
        Hy_fundo = np.full((ny, nx), params["H0"] * np.sin(angle_rad), dtype=np.float64)
    d_Hx_fundo = cuda.to_device(np.ascontiguousarray(Hx_fundo, dtype=real))
    d_Hy_fundo = cuda.to_device(np.ascontiguousarray(Hy_fundo, dtype=real))

    tem_campo = params["H0"] > 0.0
    rho_flat = d_rho.reshape(ny * nx)

    # --- Pré-convergência do potencial magnético (warm-up SOR) ---
    # 400 × 15 = 6000 varreduras (ver nota em main.py): as 30 chamadas antigas
    # deixavam o campo ~20% errado no primeiro passo.
    # Na retomada o psi convergido vem do checkpoint — não repetir.
    if tem_campo and ck is None:
        calcula_chi(d_phi_in, d_chi, params["CHI_MAX"])
        for _ in range(400):
            solve_poisson_magnetic_gpu(d_psi, d_chi, d_Hx_fundo, d_Hy_fundo,
                                       params["SOR_OMEGA"])

    # --- Ciclo de Integração Temporal (tudo no device) ---
    for t in tqdm(range(t_ini, max_iter), initial=t_ini, total=max_iter,
                  desc=f"Integrando (GPU): {params['id_caso']}"):

        # A. Solução Magnética (Poisson/SOR red-black)
        if tem_campo:
            calcula_chi(d_phi_in, d_chi, params["CHI_MAX"])
            solve_poisson_magnetic_gpu(d_psi, d_chi, d_Hx_fundo, d_Hy_fundo,
                                       params["SOR_OMEGA"])

        # B. Dinâmica de Interface (Cahn-Hilliard)
        if params["CH_SUBSTEPS"] > 0:
            for _ in range(params["CH_SUBSTEPS"]):
                cahn_hilliard_substep_gpu(
                    d_phi_in, d_phi_out, d_mu, d_ux, d_uy,
                    params["BETA"], params["KAPPA"], params["DT_CH"],
                    params["M_MOBILITY"], is_periodic
                )
                d_phi_in, d_phi_out = d_phi_out, d_phi_in

        # C. Hidrodinâmica (LBM D2Q9)
        lbm_step_gpu(
            d_f_in, d_f_out, d_phi_in, d_psi, d_rho, d_ux, d_uy, d_chi, d_K,
            d_Fx, d_Fy,
            params["TAU_IN"], params["TAU_OUT"], params["U_INLET"],
            params["BETA"], params["KAPPA"], is_periodic, d_Hx_fundo, d_Hy_fundo,
            params.get("VISC_LINEAR", False)
        )
        d_f_in, d_f_out = d_f_out, d_f_in

        # D. Diagnóstico de massa (redução no device, acumulada em float64)
        mass_history[t] = soma_dispositivo(rho_flat, d_buf_massa)

        # E. Exportação VTK (única cópia device->host do loop; sempre em f64
        # para o pós-processamento a jusante não depender da precisão da GPU)
        if t in checkpoints:
            somente_phi = params.get("VTK_SOMENTE_PHI", False)
            if somente_phi:
                phi_h = d_phi_in.copy_to_host().astype(np.float64)
                psi_h = rho_h = ux_h = uy_h = np.zeros_like(phi_h)
            else:
                phi_h = d_phi_in.copy_to_host().astype(np.float64)
                psi_h = d_psi.copy_to_host().astype(np.float64)
                rho_h = d_rho.copy_to_host().astype(np.float64)
                ux_h = d_ux.copy_to_host().astype(np.float64)
                uy_h = d_uy.copy_to_host().astype(np.float64)
            post_process.export_fields_vtk(
                phi_h, psi_h, rho_h, ux_h, uy_h,
                t, base_dir, Hx_fundo, Hy_fundo, somente_phi=somente_phi
            )

        # F. Checkpoint periódico (t+1 = próximo passo a executar)
        if ckpt_cada > 0 and (t + 1) % ckpt_cada == 0 and (t + 1) < max_iter:
            cuda.synchronize()
            _salva_checkpoint(ckpt_path, t + 1, base_dir,
                              tempo_acum + (time.time() - start_time),
                              mass_history, d_f_in, d_phi_in, d_psi, d_ux, d_uy)

    cuda.synchronize()
    exec_duration = tempo_acum + (time.time() - start_time)

    # --- Finalização: traz os campos de volta e reusa o pós-processamento ---
    phi_final = d_phi_in.copy_to_host().astype(np.float64)
    rho_final = d_rho.copy_to_host().astype(np.float64)

    post_process.export_time_series(mass_history, time_steps, base_dir)
    post_process.export_simulation_log(params, mass_history, exec_duration, base_dir,
                                       alertas_extras=avisos_precisao)

    if params["CH_SUBSTEPS"] == 0 and params["mode_m"] == 0:
        post_process.validate_darcy_flow(rho_final, params, base_dir)
    elif params["mode_m"] == -1:
        print(f"\n[OK] Simulação de Laplace concluída. Use 'valida_laplace.py'.")
    else:
        post_process.export_tip_position(phi_final, base_dir)

    # Concluiu: remove o checkpoint p/ um rerun futuro deste caso comecar do zero.
    if os.path.exists(ckpt_path):
        os.remove(ckpt_path)

    print(f"\nFinalizado (GPU): {params['id_caso']} | Tempo: {exec_duration:.2f}s\n")
