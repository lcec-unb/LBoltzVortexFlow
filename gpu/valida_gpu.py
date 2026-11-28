# gpu/valida_gpu.py
# Validação do port CUDA: roda o MESMO caso nos kernels de CPU (numba njit)
# e de GPU (numba cuda) e compara os campos ao final, passo a passo do
# pipeline de main.py (Poisson -> Cahn-Hilliard -> LBM), sem I/O de arquivos.
#
# Expectativa:
#   - Sem campo magnético (H0=0): CPU e GPU executam operações idênticas por
#     célula; diferenças vêm só de arredondamento (contração FMA no PTX) e
#     devem ficar em ~1e-12 relativo, mesmo após centenas de passos.
#   - Com campo (H0>0): o SOR da GPU é red-black e o da CPU é Gauss-Seidel
#     com prange sobre linhas — que é NÃO-DETERMINÍSTICO (linhas leem vizinhas
#     em atualização concorrente): duas rodadas CPU idênticas diferem entre si
#     na mesma ordem de grandeza que CPU x GPU (medido: dif rel de grad_y ~15%
#     nos dois casos). Além disso, com chi != 0 no inlet e H_ANGLE=0 o RHS é
#     incompatível com o contorno Neumann puro (soma != 0): psi é singular
#     (definido a menos de constante que deriva no tempo) e só o GRADIENTE tem
#     significado físico. O teste 3 portanto compara phi/rho/u com escala
#     física (U_INLET) e o gradiente de psi contra a banda de
#     não-determinismo da própria CPU.
#
# Uso:
#   python gpu/valida_gpu.py            # três testes de equivalência
#   python gpu/valida_gpu.py --bench    # benchmark CPU x GPU no grid 2048x1024
import argparse
import sys
import time
import numpy as np

sys.path.insert(0, ".")

from initialization.initialization import initialize_fields
from Magnetismo.poisson import solve_poisson_magnetic
from cahn_hilliard.cahn_hilliard import cahn_hilliard_substep
from lbm.lbm import lbm_step

from numba import cuda
from gpu.kernels_gpu import (
    calcula_chi,
    cahn_hilliard_substep_gpu, solve_poisson_magnetic_gpu, lbm_step_gpu,
)


def caso_base(**overrides):
    p = {
        "id_caso": "valida_gpu",
        "mode_m": 1, "amplitude": 4.0,
        "NY": 128, "NX": 256,
        "MAX_ITER": 200, "SNAPSHOT_STEPS": 2,
        "TAU_IN": 1.0, "TAU_OUT": 1.0,
        "U_INLET": 0.0015, "K_0": 33.0,
        "M_MOBILITY": 0.05, "SIGMA": 6.25e-05, "INTERFACE_WIDTH": 4.0,
        "CH_SUBSTEPS": 4,
        "H0": 0.0, "CHI_MAX": 1.5, "SOR_OMEGA": 1.85, "H_ANGLE": 0.0,
        "VISC_LINEAR": False, "X_CENTER": 80.0,
    }
    p.update(overrides)
    sigma, w = p["SIGMA"], p["INTERFACE_WIDTH"]
    p["BETA"] = (3.0 * sigma) / (8.0 * w)
    p["KAPPA"] = (3.0 * sigma * w) / 4.0
    p["DT_CH"] = 1.0 / p["CH_SUBSTEPS"] if p["CH_SUBSTEPS"] > 0 else 0
    return p


def roda_cpu(p, n_passos):
    (f_a, f_b), (phi_a, phi_b), psi, rho, u_x, u_y, K_field, (Fx, Fy, mu_b) = \
        initialize_fields(p)
    f_in, f_out = f_a, f_b
    phi_in, phi_out = phi_a, phi_b
    is_periodic = (p["mode_m"] == -1)

    # Campo de fundo é campo (ny,nx) desde a habilitação do ímã real; aqui,
    # uniforme = array constante.
    ang = np.radians(p["H_ANGLE"])
    Hx = np.full(phi_a.shape, p["H0"] * np.cos(ang), dtype=np.float64)
    Hy = np.full(phi_a.shape, p["H0"] * np.sin(ang), dtype=np.float64)

    if p["H0"] > 0.0:
        chi_init = np.clip((phi_in + 1.0) * 0.5, 0.0, 1.0) * p["CHI_MAX"]
        for _ in range(30):
            psi = solve_poisson_magnetic(psi, chi_init, Hx, Hy, p["SOR_OMEGA"])

    for _ in range(n_passos):
        if p["H0"] > 0.0:
            chi = np.clip((phi_in + 1.0) * 0.5, 0.0, 1.0) * p["CHI_MAX"]
            psi = solve_poisson_magnetic(psi, chi, Hx, Hy, p["SOR_OMEGA"])
        else:
            chi = np.zeros_like(phi_in)
        for _ in range(p["CH_SUBSTEPS"]):
            cahn_hilliard_substep(phi_in, phi_out, mu_b, u_x, u_y,
                                  p["BETA"], p["KAPPA"], p["DT_CH"],
                                  p["M_MOBILITY"], is_periodic)
            phi_in, phi_out = phi_out, phi_in
        lbm_step(f_in, f_out, phi_in, psi, rho, u_x, u_y, chi, K_field, Fx, Fy,
                 p["TAU_IN"], p["TAU_OUT"], p["U_INLET"],
                 p["BETA"], p["KAPPA"], is_periodic, Hx, Hy,
                 p.get("VISC_LINEAR", False))
        f_in, f_out = f_out, f_in

    return dict(phi=phi_in, psi=psi, rho=rho, u_x=u_x, u_y=u_y,
                massa=np.sum(rho))


def roda_gpu(p, n_passos, real=np.float64):
    (f_a, f_b), (phi_a, phi_b), psi, rho, u_x, u_y, K_field, (Fx, Fy, mu_b) = \
        initialize_fields(p)
    is_periodic = (p["mode_m"] == -1)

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
    d_mu = cuda.to_device(mu_b.astype(real))
    d_chi = cuda.to_device(np.zeros(phi_a.shape, dtype=real))

    ang = np.radians(p["H_ANGLE"])
    Hx = cuda.to_device(np.full(phi_a.shape, p["H0"] * np.cos(ang), dtype=real))
    Hy = cuda.to_device(np.full(phi_a.shape, p["H0"] * np.sin(ang), dtype=real))

    if p["H0"] > 0.0:
        calcula_chi(d_phi_in, d_chi, p["CHI_MAX"])
        for _ in range(30):
            solve_poisson_magnetic_gpu(d_psi, d_chi, Hx, Hy, p["SOR_OMEGA"])

    for _ in range(n_passos):
        if p["H0"] > 0.0:
            calcula_chi(d_phi_in, d_chi, p["CHI_MAX"])
            solve_poisson_magnetic_gpu(d_psi, d_chi, Hx, Hy, p["SOR_OMEGA"])
        for _ in range(p["CH_SUBSTEPS"]):
            cahn_hilliard_substep_gpu(d_phi_in, d_phi_out, d_mu, d_ux, d_uy,
                                      p["BETA"], p["KAPPA"], p["DT_CH"],
                                      p["M_MOBILITY"], is_periodic)
            d_phi_in, d_phi_out = d_phi_out, d_phi_in
        lbm_step_gpu(d_f_in, d_f_out, d_phi_in, d_psi, d_rho, d_ux, d_uy,
                     d_chi, d_K, d_Fx, d_Fy,
                     p["TAU_IN"], p["TAU_OUT"], p["U_INLET"],
                     p["BETA"], p["KAPPA"], is_periodic, Hx, Hy,
                     p.get("VISC_LINEAR", False))
        d_f_in, d_f_out = d_f_out, d_f_in

    cuda.synchronize()
    f8 = np.float64
    rho_h = d_rho.copy_to_host().astype(f8)
    return dict(phi=d_phi_in.copy_to_host().astype(f8),
                psi=d_psi.copy_to_host().astype(f8),
                rho=rho_h,
                u_x=d_ux.copy_to_host().astype(f8),
                u_y=d_uy.copy_to_host().astype(f8),
                massa=float(np.sum(rho_h)))


def compara(nome, cpu, gpu, tol, escala_min=None, campos=("phi", "rho", "u_x", "u_y", "psi")):
    """escala_min: piso por campo para a escala do erro relativo (evita
    inflar o rel de campos cuja magnitude é ~0, como u_y no regime linear)."""
    escala_min = escala_min or {}
    print(f"\n=== {nome} ===")
    ok = True
    for campo in campos:
        a, b = cpu[campo], gpu[campo]
        dmax = np.max(np.abs(a - b))
        escala = max(np.max(np.abs(a)), escala_min.get(campo, 0.0), 1e-300)
        rel = dmax / escala
        status = "OK " if rel <= tol else "FALHA"
        if rel > tol:
            ok = False
        print(f"  {campo:4s}: max|dif|={dmax:.3e}  rel={rel:.3e}  [{status}] (tol={tol:.0e})")
    dm = abs(cpu["massa"] - gpu["massa"]) / abs(cpu["massa"])
    print(f"  massa: CPU={cpu['massa']:.12e}  GPU={gpu['massa']:.12e}  rel={dm:.3e}")
    return ok


def compara_grad_psi(cpu, gpu, tol_abs):
    """psi é singular (Neumann puro + RHS incompatível): só o gradiente
    entra na força de Maxwell. Compara grad(psi) com tolerância absoluta
    calibrada pela banda de não-determinismo do próprio solver CPU."""
    def grads(psi):
        gx = 0.5 * (psi[:, 2:] - psi[:, :-2])
        gy = 0.5 * (np.roll(psi, -1, 0) - np.roll(psi, 1, 0))[:, 1:-1]
        return gx, gy
    gxc, gyc = grads(cpu["psi"])
    gxg, gyg = grads(gpu["psi"])
    dx = np.max(np.abs(gxc - gxg))
    dy = np.max(np.abs(gyc - gyg))
    ok = dx <= tol_abs and dy <= tol_abs
    status = "OK " if ok else "FALHA"
    print(f"  grad(psi): |dif_x|={dx:.3e}  |dif_y|={dy:.3e}  [{status}] "
          f"(tol abs={tol_abs:.0e}, banda do proprio SOR CPU ~4e-5)")
    return ok


def benchmark(n_passos=50):
    # Caso pesado real (grid do sweep de ramificação), sem heterogeneidade
    # de K para não depender de FFT/seed, e com magnetismo ligado.
    p = caso_base(NY=1024, NX=2048, mode_m=3, amplitude=40.0,
                  X_CENTER=500.0, K_0=2097.0, CH_SUBSTEPS=60,
                  H0=0.002676, U_INLET=0.0015)

    print(f"\n=== BENCHMARK {p['NX']}x{p['NY']}, CH_SUBSTEPS={p['CH_SUBSTEPS']}, "
          f"H0>0, {n_passos} passos ===")

    # Warm-up JIT (1 passo) fora da medição, para os dois lados
    roda_cpu(p, 1)
    t0 = time.perf_counter()
    roda_cpu(p, n_passos)
    t_cpu = (time.perf_counter() - t0) / n_passos

    roda_gpu(p, 1)
    t0 = time.perf_counter()
    roda_gpu(p, n_passos)
    t_gpu = (time.perf_counter() - t0) / n_passos

    mlups_cpu = p["NX"] * p["NY"] / t_cpu / 1e6
    mlups_gpu = p["NX"] * p["NY"] / t_gpu / 1e6
    print(f"  CPU: {t_cpu * 1e3:8.2f} ms/passo  ({mlups_cpu:7.1f} MLUP/s no passo completo)")
    print(f"  GPU: {t_gpu * 1e3:8.2f} ms/passo  ({mlups_gpu:7.1f} MLUP/s no passo completo)")
    print(f"  Speedup: {t_cpu / t_gpu:.1f}x")
    est_h = t_gpu * 250000 / 3600
    print(f"  Estimativa p/ 250k passos na GPU: {est_h:.1f} h "
          f"(CPU: {t_cpu * 250000 / 3600:.1f} h)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", action="store_true", help="benchmark no grid 2048x1024")
    ap.add_argument("--passos", type=int, default=200)
    args = ap.parse_args()

    if args.bench:
        benchmark()
        sys.exit(0)

    n = args.passos
    tudo_ok = True

    # 1. Digitação viscosa sem campo (caminho LSA padrão): equivalência estrita
    p = caso_base(H0=0.0)
    tudo_ok &= compara(f"Teste 1: LSA sem campo, {n} passos (equivalencia estrita)",
                       roda_cpu(p, n), roda_gpu(p, n), tol=1e-9)

    # 2. Caixa periódica (Young-Laplace, mode_m=-1): equivalência estrita
    p = caso_base(mode_m=-1, H0=0.0, X_CENTER=128.0)
    tudo_ok &= compara(f"Teste 2: caixa periodica (Young-Laplace), {n} passos",
                       roda_cpu(p, n), roda_gpu(p, n), tol=1e-9)

    # 3. Ferrofluido (H0>0): SOR red-black x Gauss-Seidel não-determinístico.
    #    Velocidades com escala física U_INLET; psi comparado pelo gradiente.
    p = caso_base(H0=0.002676, CHI_MAX=1.5)
    r_cpu, r_gpu = roda_cpu(p, n), roda_gpu(p, n)
    u_ref = p["U_INLET"]
    tudo_ok &= compara(f"Teste 3: com campo magnetico, {n} passos (SOR red-black)",
                       r_cpu, r_gpu, tol=1e-3,
                       escala_min={"u_x": u_ref, "u_y": u_ref},
                       campos=("phi", "rho", "u_x", "u_y"))
    tudo_ok &= compara_grad_psi(r_cpu, r_gpu, tol_abs=1e-4)

    # ------------------------------------------------------------------
    # float32 (informativo): GPU f32 vs CPU f64. Não reprova a suíte —
    # gera o veredito de "o f32 é adequado?" para o usuário decidir.
    # Riscos conhecidos: o gradiente de Darcy é ~3.6e-7/célula (poucos
    # epsilons do f32 em rho~1) e a LSA mede perturbações minúsculas.
    # ------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("PRECISAO FLOAT32 (GPU f32 vs CPU f64) — informativo")
    # Tolerância de "usabilidade": medições (2026-07-14) mostram que o erro
    # SATURA (u_x ~0.1-0.3% de U_INLET, deriva de massa ~7e-6 em 1600 passos,
    # nao cresce sem limite). phi difere como um leve deslocamento de fase da
    # interface — equivale a uma semente de perturbação ligeiramente diferente.
    tol_f32 = 5e-3
    p = caso_base(H0=0.0)
    u_ref = p["U_INLET"]
    ok_f32 = compara(f"Teste 4: LSA sem campo, {n} passos, GPU float32",
                     roda_cpu(p, n), roda_gpu(p, n, real=np.float32), tol=tol_f32,
                     escala_min={"u_x": u_ref, "u_y": u_ref},
                     campos=("phi", "rho", "u_x", "u_y"))

    p = caso_base(H0=0.002676, CHI_MAX=1.5)
    r_cpu, r_g32 = roda_cpu(p, n), roda_gpu(p, n, real=np.float32)
    ok_f32 &= compara(f"Teste 5: com campo magnetico, {n} passos, GPU float32",
                      r_cpu, r_g32, tol=tol_f32,
                      escala_min={"u_x": u_ref, "u_y": u_ref},
                      campos=("phi", "rho", "u_x", "u_y"))
    ok_f32 &= compara_grad_psi(r_cpu, r_g32, tol_abs=1e-4)

    print("\n" + ("TODOS OS TESTES f64 PASSARAM" if tudo_ok else "HA FALHAS NO f64 - investigar"))
    print("FLOAT32: " + ("erros saturados nas escalas fisicas -> UTILIZAVEL para "
                         "exploracao NAO-LINEAR (ramificacao etc.); para validacao "
                         "LSA de taxa de crescimento, manter float64"
                         if ok_f32 else
                         "INADEQUADO alem da banda esperada - usar float64"))
    sys.exit(0 if tudo_ok else 1)
