# gpu/benchmark_gpu.py
# Benchmark por fase física do passo de tempo: CPU (numba njit) x GPU float64
# x GPU float32, no grid de produção do caso de ramificação (2048x1024,
# CH_SUBSTEPS=60, campo magnético ligado). Salva os resultados em
# Relatorios/Benchmark_GPU/ (csv + tabela LaTeX) — código fica em gpu/,
# resultados vão para Relatorios/ (convenção do projeto).
#
# Fases medidas (por passo, média de N passos, warm-up JIT excluído):
#   Poisson  : chi = f(phi) + 15 varreduras SOR
#   CH       : CH_SUBSTEPS substeps de Cahn-Hilliard
#   LBM      : forças + colisão/streaming + Zou/He
#   Massa    : redução sum(rho) (diagnóstico por passo)
# O tempo de GPU é medido com cuda.synchronize() ao fim de cada fase (o custo
# da sincronização extra fica embutido; sem VTK nos dois lados).
#
# Uso: python gpu/benchmark_gpu.py [--passos-cpu 15] [--passos-gpu 40]
#      python gpu/benchmark_gpu.py --grids 512x512,1024x1024,2048x1024
# Com --grids (NXxNY separados por vírgula) roda o estudo de ESCALABILIDADE e
# salva em escalabilidade_gpu.{csv,json} + tabela_escalabilidade_gpu.tex, sem
# tocar nos arquivos do benchmark de produção (benchmark_gpu.*).
import argparse
import json
import os
import sys
import time
from datetime import datetime

import numpy as np

sys.path.insert(0, ".")

from initialization.initialization import initialize_fields
from Magnetismo.poisson import solve_poisson_magnetic
from cahn_hilliard.cahn_hilliard import cahn_hilliard_substep
from lbm.lbm import lbm_step

from numba import cuda
from gpu.kernels_gpu import (
    calcula_chi, soma_dispositivo,
    cahn_hilliard_substep_gpu, solve_poisson_magnetic_gpu, lbm_step_gpu,
)
from gpu.valida_gpu import caso_base

FASES = ("Poisson", "Cahn-Hilliard", "LBM", "Massa")
OUT_DIR = os.path.join("Relatorios", "Benchmark_GPU")


def caso_producao(nx=2048, ny=1024):
    # Espelha o caso Ramif_NY1024_Khetero (casos.json), sem K heterogêneo
    # para o benchmark não depender de FFT/seed. Grid parametrizável para o
    # estudo de escalabilidade: só NX/NY/X_CENTER mudam (física idêntica),
    # mantendo a mesma mistura de fases por passo em todos os tamanhos.
    return caso_base(NY=ny, NX=nx, mode_m=3, amplitude=40.0,
                     X_CENTER=min(500.0, nx / 4.0), K_0=2097.0,
                     CH_SUBSTEPS=60, H0=0.002676, U_INLET=0.0015)


def fases_cpu(p, n_passos):
    (f_a, f_b), (phi_a, phi_b), psi, rho, u_x, u_y, K_field, (Fx, Fy, mu_b) = \
        initialize_fields(p)
    f_in, f_out = f_a, f_b
    phi_in, phi_out = phi_a, phi_b
    is_periodic = (p["mode_m"] == -1)
    # Campo de fundo é campo (ny,nx) desde a habilitação do ímã real; uniforme
    # = array constante.
    ang = np.radians(p["H_ANGLE"])
    Hx = np.full(phi_a.shape, p["H0"] * np.cos(ang), dtype=np.float64)
    Hy = np.full(phi_a.shape, p["H0"] * np.sin(ang), dtype=np.float64)

    t_fase = dict.fromkeys(FASES, 0.0)
    # warm-up JIT: um passo completo fora da medição
    for medir in (False, True):
        passos = n_passos if medir else 1
        for _ in range(passos):
            t0 = time.perf_counter()
            if p["H0"] > 0.0:
                chi = np.clip((phi_in + 1.0) * 0.5, 0.0, 1.0) * p["CHI_MAX"]
                psi = solve_poisson_magnetic(psi, chi, Hx, Hy, p["SOR_OMEGA"])
            else:
                chi = np.zeros_like(phi_in)
            t1 = time.perf_counter()
            for _ in range(p["CH_SUBSTEPS"]):
                cahn_hilliard_substep(phi_in, phi_out, mu_b, u_x, u_y,
                                      p["BETA"], p["KAPPA"], p["DT_CH"],
                                      p["M_MOBILITY"], is_periodic)
                phi_in, phi_out = phi_out, phi_in
            t2 = time.perf_counter()
            lbm_step(f_in, f_out, phi_in, psi, rho, u_x, u_y, chi, K_field,
                     Fx, Fy, p["TAU_IN"], p["TAU_OUT"], p["U_INLET"],
                     p["BETA"], p["KAPPA"], is_periodic, Hx, Hy,
                     p.get("VISC_LINEAR", False))
            f_in, f_out = f_out, f_in
            t3 = time.perf_counter()
            _ = np.sum(rho)
            t4 = time.perf_counter()
            if medir:
                t_fase["Poisson"] += t1 - t0
                t_fase["Cahn-Hilliard"] += t2 - t1
                t_fase["LBM"] += t3 - t2
                t_fase["Massa"] += t4 - t3
    return {k: v / n_passos * 1e3 for k, v in t_fase.items()}


def fases_gpu(p, n_passos, real):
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
    d_buf = cuda.device_array(1, dtype=np.float64)
    ny, nx = phi_a.shape
    rho_flat = d_rho.reshape(ny * nx)

    ang = np.radians(p["H_ANGLE"])
    Hx = cuda.to_device(np.full(phi_a.shape, p["H0"] * np.cos(ang), dtype=real))
    Hy = cuda.to_device(np.full(phi_a.shape, p["H0"] * np.sin(ang), dtype=real))

    t_fase = dict.fromkeys(FASES, 0.0)
    for medir in (False, True):
        passos = n_passos if medir else 1
        for _ in range(passos):
            cuda.synchronize()
            t0 = time.perf_counter()
            if p["H0"] > 0.0:
                calcula_chi(d_phi_in, d_chi, p["CHI_MAX"])
                solve_poisson_magnetic_gpu(d_psi, d_chi, Hx, Hy, p["SOR_OMEGA"])
            cuda.synchronize()
            t1 = time.perf_counter()
            for _ in range(p["CH_SUBSTEPS"]):
                cahn_hilliard_substep_gpu(d_phi_in, d_phi_out, d_mu, d_ux, d_uy,
                                          p["BETA"], p["KAPPA"], p["DT_CH"],
                                          p["M_MOBILITY"], is_periodic)
                d_phi_in, d_phi_out = d_phi_out, d_phi_in
            cuda.synchronize()
            t2 = time.perf_counter()
            lbm_step_gpu(d_f_in, d_f_out, d_phi_in, d_psi, d_rho, d_ux, d_uy,
                         d_chi, d_K, d_Fx, d_Fy,
                         p["TAU_IN"], p["TAU_OUT"], p["U_INLET"],
                         p["BETA"], p["KAPPA"], is_periodic, Hx, Hy,
                         p.get("VISC_LINEAR", False))
            d_f_in, d_f_out = d_f_out, d_f_in
            cuda.synchronize()
            t3 = time.perf_counter()
            _ = soma_dispositivo(rho_flat, d_buf)
            t4 = time.perf_counter()
            if medir:
                t_fase["Poisson"] += t1 - t0
                t_fase["Cahn-Hilliard"] += t2 - t1
                t_fase["LBM"] += t3 - t2
                t_fase["Massa"] += t4 - t3
    return {k: v / n_passos * 1e3 for k, v in t_fase.items()}


def salva_resultados(p, res, meta):
    os.makedirs(OUT_DIR, exist_ok=True)
    linhas = list(FASES) + ["TOTAL"]

    def total(d):
        return sum(d.values())

    tab = []
    for fase in linhas:
        cpu = res["cpu"][fase] if fase != "TOTAL" else total(res["cpu"])
        g64 = res["gpu64"][fase] if fase != "TOTAL" else total(res["gpu64"])
        g32 = res["gpu32"][fase] if fase != "TOTAL" else total(res["gpu32"])
        tab.append(dict(fase=fase, cpu_ms=cpu, gpu_f64_ms=g64, gpu_f32_ms=g32,
                        speedup_f64=cpu / g64 if g64 > 0 else float("nan"),
                        speedup_f32=cpu / g32 if g32 > 0 else float("nan")))

    # CSV
    csv_path = os.path.join(OUT_DIR, "benchmark_gpu.csv")
    with open(csv_path, "w", encoding="utf-8") as fh:
        fh.write("fase,cpu_ms,gpu_f64_ms,gpu_f32_ms,speedup_f64,speedup_f32\n")
        for r in tab:
            fh.write(f"{r['fase']},{r['cpu_ms']:.3f},{r['gpu_f64_ms']:.3f},"
                     f"{r['gpu_f32_ms']:.3f},{r['speedup_f64']:.2f},{r['speedup_f32']:.2f}\n")

    # Tabela LaTeX
    tex_path = os.path.join(OUT_DIR, "tabela_benchmark_gpu.tex")
    with open(tex_path, "w", encoding="utf-8") as fh:
        fh.write(
            "% Gerado por gpu/benchmark_gpu.py em " + meta["data"] + "\n"
            "% Grid " + meta["grid"] + ", CH_SUBSTEPS=" + str(p["CH_SUBSTEPS"]) +
            ", campo magnetico ligado, sem export VTK.\n"
            "\\begin{table}[htb]\n\\centering\n"
            "\\caption{Tempo por passo de tempo e por fase f\\'isica: CPU "
            "(Numba paralelo) vs GPU (" + meta["gpu"] + "), precis\\~oes dupla e "
            "simples. Grid $2048\\times1024$, 60 subpassos de Cahn--Hilliard, "
            "solver magn\\'etico ativo.}\n"
            "\\label{tab:benchmark_gpu}\n"
            "\\begin{tabular}{lrrrrr}\n\\hline\n"
            "Fase & CPU (ms) & GPU f64 (ms) & GPU f32 (ms) & $S_{f64}$ & $S_{f32}$ \\\\\n"
            "\\hline\n")
        for r in tab:
            nome = r["fase"] if r["fase"] != "TOTAL" else "\\textbf{Total}"
            fh.write(f"{nome} & {r['cpu_ms']:.1f} & {r['gpu_f64_ms']:.1f} & "
                     f"{r['gpu_f32_ms']:.1f} & {r['speedup_f64']:.1f}$\\times$ & "
                     f"{r['speedup_f32']:.1f}$\\times$ \\\\\n")
        fh.write("\\hline\n\\end{tabular}\n\\end{table}\n")

    # JSON com metadados (reprodutibilidade)
    json_path = os.path.join(OUT_DIR, "benchmark_gpu.json")
    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(dict(meta=meta, parametros={k: v for k, v in p.items()
                                              if k != "comment"},
                       tabela=tab), fh, indent=2, ensure_ascii=False)

    return tab, (csv_path, tex_path, json_path)


def salva_escalabilidade(linhas_grid, meta):
    # linhas_grid: [dict(grid, nx, ny, nos, res={cpu,gpu64,gpu32})]
    os.makedirs(OUT_DIR, exist_ok=True)

    def total(d):
        return sum(d.values())

    # CSV por grid E por fase (dado completo p/ figuras)
    csv_path = os.path.join(OUT_DIR, "escalabilidade_gpu.csv")
    with open(csv_path, "w", encoding="utf-8") as fh:
        fh.write("grid,nos,fase,cpu_ms,gpu_f64_ms,gpu_f32_ms,"
                 "speedup_f64,speedup_f32\n")
        for g in linhas_grid:
            for fase in list(FASES) + ["TOTAL"]:
                cpu = g["res"]["cpu"][fase] if fase != "TOTAL" else total(g["res"]["cpu"])
                g64 = g["res"]["gpu64"][fase] if fase != "TOTAL" else total(g["res"]["gpu64"])
                g32 = g["res"]["gpu32"][fase] if fase != "TOTAL" else total(g["res"]["gpu32"])
                fh.write(f"{g['grid']},{g['nos']},{fase},{cpu:.3f},{g64:.3f},"
                         f"{g32:.3f},{cpu / g64:.2f},{cpu / g32:.2f}\n")

    # Tabela LaTeX compacta: uma linha por grid (totais por passo)
    tex_path = os.path.join(OUT_DIR, "tabela_escalabilidade_gpu.tex")
    with open(tex_path, "w", encoding="utf-8") as fh:
        fh.write(
            "% Gerado por gpu/benchmark_gpu.py --grids em " + meta["data"] + "\n"
            "% Mesmo caso fisico do benchmark de producao; so o grid varia.\n"
            "\\begin{table}[htb]\n\\centering\n"
            "\\caption{Escalabilidade com o tamanho do grid: tempo total por "
            "passo de tempo, CPU (Numba paralelo) vs GPU (" + meta["gpu"] + "), "
            "precis\\~oes dupla e simples. Mesmo caso f\\'isico do benchmark "
            "por fase (60 subpassos de Cahn--Hilliard, solver magn\\'etico "
            "ativo, sem export VTK).}\n"
            "\\label{tab:escalabilidade_gpu}\n"
            "\\begin{tabular}{lrrrrrr}\n\\hline\n"
            "Grid & n\\'os ($10^6$) & CPU (ms) & GPU f64 (ms) & GPU f32 (ms) & "
            "$S_{f64}$ & $S_{f32}$ \\\\\n\\hline\n")
        for g in linhas_grid:
            cpu, g64, g32 = (total(g["res"]["cpu"]), total(g["res"]["gpu64"]),
                             total(g["res"]["gpu32"]))
            fh.write(f"${g['nx']}\\times{g['ny']}$ & {g['nos'] / 1e6:.2f} & "
                     f"{cpu:.1f} & {g64:.1f} & {g32:.1f} & "
                     f"{cpu / g64:.1f}$\\times$ & {cpu / g32:.1f}$\\times$ \\\\\n")
        fh.write("\\hline\n\\end{tabular}\n\\end{table}\n")

    json_path = os.path.join(OUT_DIR, "escalabilidade_gpu.json")
    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(dict(meta=meta,
                       grids=[{k: v for k, v in g.items()} for g in linhas_grid]),
                  fh, indent=2, ensure_ascii=False)

    return csv_path, tex_path, json_path


def roda_um_grid(p, passos_cpu, passos_gpu):
    print(f"CPU ({passos_cpu} passos)...")
    res = {"cpu": fases_cpu(p, passos_cpu)}
    print(f"GPU float64 ({passos_gpu} passos)...")
    res["gpu64"] = fases_gpu(p, passos_gpu, np.float64)
    print(f"GPU float32 ({passos_gpu} passos)...")
    res["gpu32"] = fases_gpu(p, passos_gpu, np.float32)
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--passos-cpu", type=int, default=15)
    ap.add_argument("--passos-gpu", type=int, default=40)
    ap.add_argument("--grids", type=str, default=None,
                    help="Lista NXxNY separada por virgula p/ estudo de "
                         "escalabilidade, ex.: 512x512,1024x1024,2048x1024")
    args = ap.parse_args()

    gpu_nome = cuda.get_current_device().name
    if isinstance(gpu_nome, bytes):
        gpu_nome = gpu_nome.decode()

    if args.grids:
        linhas_grid = []
        meta = dict(data=datetime.now().strftime("%Y-%m-%d %H:%M"),
                    gpu=gpu_nome, passos_cpu=args.passos_cpu,
                    passos_gpu=args.passos_gpu)
        for spec in args.grids.split(","):
            nx, ny = (int(v) for v in spec.lower().strip().split("x"))
            p = caso_producao(nx=nx, ny=ny)
            print(f"\n=== Escalabilidade: grid {nx}x{ny} | GPU: {gpu_nome} ===")
            res = roda_um_grid(p, args.passos_cpu, args.passos_gpu)
            linhas_grid.append(dict(grid=f"{nx}x{ny}", nx=nx, ny=ny,
                                    nos=nx * ny, res=res))
        arquivos = salva_escalabilidade(linhas_grid, meta)

        def total(d):
            return sum(d.values())

        print(f"\n{'Grid':<12} {'nos(M)':>7} {'CPU':>10} {'GPU f64':>10} "
              f"{'GPU f32':>10} {'S64':>6} {'S32':>6}")
        for g in linhas_grid:
            cpu, g64, g32 = (total(g["res"]["cpu"]), total(g["res"]["gpu64"]),
                             total(g["res"]["gpu32"]))
            print(f"{g['grid']:<12} {g['nos'] / 1e6:>7.2f} {cpu:>8.1f}ms "
                  f"{g64:>8.1f}ms {g32:>8.1f}ms {cpu / g64:>5.1f}x "
                  f"{cpu / g32:>5.1f}x")
        print("\nSalvo em: " + ", ".join(arquivos))
        sys.exit(0)

    p = caso_producao()
    meta = dict(data=datetime.now().strftime("%Y-%m-%d %H:%M"),
                gpu=gpu_nome,
                grid=f"{p['NX']}x{p['NY']}",
                passos_cpu=args.passos_cpu, passos_gpu=args.passos_gpu)

    print(f"Benchmark {meta['grid']} | GPU: {gpu_nome}")
    res = roda_um_grid(p, args.passos_cpu, args.passos_gpu)

    tab, arquivos = salva_resultados(p, res, meta)

    print(f"\n{'Fase':<15} {'CPU':>10} {'GPU f64':>10} {'GPU f32':>10} {'S64':>7} {'S32':>7}")
    for r in tab:
        print(f"{r['fase']:<15} {r['cpu_ms']:>8.1f}ms {r['gpu_f64_ms']:>8.1f}ms "
              f"{r['gpu_f32_ms']:>8.1f}ms {r['speedup_f64']:>6.1f}x {r['speedup_f32']:>6.1f}x")

    tot = tab[-1]
    for rot, chave in (("f64", "gpu_f64_ms"), ("f32", "gpu_f32_ms")):
        print(f"  250k passos em GPU {rot}: {tot[chave] * 250000 / 3.6e6:.1f} h "
              f"(CPU: {tot['cpu_ms'] * 250000 / 3.6e6:.1f} h)")
    print("\nSalvo em: " + ", ".join(arquivos))
