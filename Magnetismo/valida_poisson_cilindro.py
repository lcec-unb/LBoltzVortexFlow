# -*- coding: utf-8 -*-
"""
Validação isolada do solver de Poisson magnetostático (Magnetismo/poisson.py).

Caso-teste: cilindro 2D (círculo) de susceptibilidade chi_1, raio R0, imerso em
meio não-magnético (chi_2 = 0), sob campo aplicado uniforme H0 na direção x.

Convenção B (perturbação), idêntica à produção:
    div(mu_r grad psi_til) = H0 . grad(mu_r)     [poisson.py, termo-fonte rhs]
    H_total = H0 - grad(psi_til)                 [reconstrução idêntica à de lbm.py]

Solução analítica 2D do cilindro transversal (NÃO confundir com a esfera 3D):
    K = (mu1 - mu2)/(mu1 + mu2)
    interior:  H = H0 * 2*mu2/(mu1+mu2) * x_chapeu               (uniforme)
    exterior:  H_x = H0*[1 + K*(R0/r)^2*cos(2*theta)]
               H_y = H0*K*(R0/r)^2*sin(2*theta)

Objetivo 1: erro relativo do campo interno (média no bulk, r <= R0 - 2W) e
            perfil na linha central vs analítico  -> fig_perfil_campo.png
Objetivo 2: resíduo RMS vs varredura SOR com omega de produção (1.85), via
            réplica instrumentada de UMA varredura + solver de produção
            chamado em laço (15 varreduras/chamada) -> fig_convergencia_sor.png

O solver de produção NÃO é alterado: é importado e chamado como está.
Observação: o ponto fixo do SOR independe de omega; por isso o Objetivo 1 usa
omega = 1.95 apenas para convergir mais rápido o MESMO sistema discreto,
enquanto o Objetivo 2 caracteriza o omega de produção (1.85).

Uso:  python Magnetismo/valida_poisson_cilindro.py
Saída: Relatorios/Validacao_Poisson/ (2 PNGs + resultados_validacao_poisson.json)
"""

import os
import sys
import json

import numpy as np
from numba import njit, prange

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if RAIZ not in sys.path:
    sys.path.insert(0, RAIZ)

from Magnetismo.poisson import solve_poisson_magnetic  # solver de PRODUÇÃO (inalterado)

# ----------------------------- parâmetros do caso-teste -----------------------------
NX, NY = 512, 512            # domínio quadrado (Y periódico, X Neumann-zero, como na produção)
R0 = 40.0                    # raio do cilindro (nós); (R0/L)^2 ~ 0.6% -> viés de imagem ~0.1%
W_INT = 4.0                  # largura tanh da interface (mesma família da validação Young-Laplace)
H0 = 0.01                    # campo aplicado em x (ordem de grandeza da produção)
CHI_LISTA = [0.1, 0.5, 1.0]  # varredura de susceptibilidade
CHI_REF = 0.5                # caso representativo para o estudo de convergência
SOR_OMEGA_PROD = 1.85        # omega de produção (casos*.json) -> Objetivo 2
SOR_OMEGA_CONV = 1.95        # omega para convergir o campo no Objetivo 1 (mesmo ponto fixo)
MAX_CHAMADAS = 2000          # cap do laço de produção: 2000 x 15 = 30000 varreduras
N_SWEEPS_ESTUDO = 20000      # varreduras máximas do estudo de convergência
FAIXA_EXCLUSAO = 2.0 * W_INT # faixa difusa excluída das métricas (~2W)

CX, CY = NX // 2, NY // 2    # centro do cilindro

DIR_SAIDA = os.path.join(RAIZ, "Relatorios", "Validacao_Poisson")

# cores CVD-seguras (Okabe-Ito), identidade reforçada por marcador (nunca só cor)
CORES = {0.1: "#0072B2", 0.5: "#D55E00", 1.0: "#009E73"}
MARCAS = {0.1: "o", 0.5: "s", 1.0: "^"}


# ----------------------------- kernels numba -----------------------------
@njit(parallel=True, cache=True)
def sor_varredura_unica(psi, chi, Hx_fundo, Hy_fundo, sor_omega):
    """Réplica de UMA varredura do laço interno de solve_poisson_magnetic
    (mesmo estêncil, mesma atualização de contorno), somente para instrumentar
    o resíduo varredura a varredura. O solver de produção não é alterado."""
    ny, nx = psi.shape
    for y in prange(ny):
        yp = (y + 1) % ny
        ym = (y - 1 + ny) % ny
        for x in range(1, nx - 1):
            mu_E = 1.0 + 0.5 * (chi[y, x + 1] + chi[y, x])
            mu_W = 1.0 + 0.5 * (chi[y, x] + chi[y, x - 1])
            mu_N = 1.0 + 0.5 * (chi[yp, x] + chi[y, x])
            mu_S = 1.0 + 0.5 * (chi[ym, x] + chi[y, x])
            denom = mu_E + mu_W + mu_N + mu_S
            rhs = Hx_fundo * (mu_E - mu_W) + Hy_fundo * (mu_N - mu_S)
            if denom > 1e-12:
                psi_new = (mu_E * psi[y, x + 1] + mu_W * psi[y, x - 1] +
                           mu_N * psi[yp, x] + mu_S * psi[ym, x] - rhs) / denom
                psi[y, x] = (1.0 - sor_omega) * psi[y, x] + sor_omega * psi_new
    for y in prange(ny):
        psi[y, 0] = psi[y, 1]
        psi[y, nx - 1] = psi[y, nx - 2]
    return psi


@njit(parallel=True, cache=True)
def residuo_rms(psi, chi, Hx_fundo, Hy_fundo):
    """Norma RMS de [div(mu_r grad psi_til) - H0.grad(mu_r)] na mesma forma
    discreta de volumes finitos do solver, sobre os nós interiores."""
    ny, nx = psi.shape
    soma_lin = np.zeros(ny)
    for y in prange(ny):
        yp = (y + 1) % ny
        ym = (y - 1 + ny) % ny
        s = 0.0
        for x in range(1, nx - 1):
            mu_E = 1.0 + 0.5 * (chi[y, x + 1] + chi[y, x])
            mu_W = 1.0 + 0.5 * (chi[y, x] + chi[y, x - 1])
            mu_N = 1.0 + 0.5 * (chi[yp, x] + chi[y, x])
            mu_S = 1.0 + 0.5 * (chi[ym, x] + chi[y, x])
            rhs = Hx_fundo * (mu_E - mu_W) + Hy_fundo * (mu_N - mu_S)
            res = (mu_E * (psi[y, x + 1] - psi[y, x]) +
                   mu_W * (psi[y, x - 1] - psi[y, x]) +
                   mu_N * (psi[yp, x] - psi[y, x]) +
                   mu_S * (psi[ym, x] - psi[y, x]) - rhs)
            s += res * res
        soma_lin[y] = s
    return np.sqrt(soma_lin.sum() / (ny * (nx - 2)))


# ----------------------------- campos e solução analítica -----------------------------
def grade_r():
    X, Y = np.meshgrid(np.arange(NX, dtype=np.float64), np.arange(NY, dtype=np.float64))
    return X - CX, Y - CY


def campo_chi(chi1):
    """Perfil tanh de largura W (mesma família da validação Young-Laplace):
    chi = chi1 dentro do cilindro, ~0 fora."""
    dx, dy = grade_r()
    r = np.sqrt(dx * dx + dy * dy)
    return chi1 * 0.5 * (1.0 - np.tanh((r - R0) / W_INT))


def campo_analitico(chi1, chi2=0.0):
    """Cilindro 2D transversal: interior uniforme + dipolo 2D no exterior."""
    mu1, mu2 = 1.0 + chi1, 1.0 + chi2
    K = (mu1 - mu2) / (mu1 + mu2)
    H_in = H0 * 2.0 * mu2 / (mu1 + mu2)
    dx, dy = grade_r()
    r2 = dx * dx + dy * dy
    r2s = np.maximum(r2, 1e-12)
    Hx_fora = H0 * (1.0 + K * R0 ** 2 * (dx * dx - dy * dy) / r2s ** 2)
    Hy_fora = H0 * K * R0 ** 2 * 2.0 * dx * dy / r2s ** 2
    dentro = r2 < R0 ** 2
    return np.where(dentro, H_in, Hx_fora), np.where(dentro, 0.0, Hy_fora), H_in, K


def reconstruir_H(psi):
    """H = H0 - grad(psi_til) com o MESMO estêncil centrado de lbm.py
    (periódico em Y; colunas x=0 e x=nx-1 excluídas, como no lbm)."""
    Hx = np.full((NY, NX), np.nan)
    Hx[:, 1:-1] = H0 - 0.5 * (psi[:, 2:] - psi[:, :-2])
    Hy = -0.5 * (np.roll(psi, -1, axis=0) - np.roll(psi, 1, axis=0))
    Hy[:, 0] = np.nan
    Hy[:, -1] = np.nan
    return Hx, Hy


# ----------------------------- laços de solução -----------------------------
def resolve_producao(chi_field, omega, max_chamadas, para_por_estagnacao=True):
    """Chama o solver de PRODUÇÃO em laço (15 varreduras/chamada), registrando
    o resíduo RMS após cada chamada. Para quando o resíduo estagna no piso
    (redução < 10% nas últimas 100 chamadas) ou no cap."""
    psi = np.zeros((NY, NX))
    hist_s = [0]
    hist_r = [residuo_rms(psi, chi_field, H0, 0.0)]
    for k in range(1, max_chamadas + 1):
        psi = solve_poisson_magnetic(psi, chi_field, H0, 0.0, omega)
        hist_s.append(15 * k)
        hist_r.append(residuo_rms(psi, chi_field, H0, 0.0))
        if para_por_estagnacao and k >= 120 and hist_r[-1] > 0.9 * hist_r[-101]:
            break
    return psi, np.array(hist_s), np.array(hist_r)


def estudo_convergencia_replica(chi_field, n_max):
    """Resíduo por varredura, partindo de psi = 0, com omega de produção."""
    psi = np.zeros((NY, NX))
    res = [residuo_rms(psi, chi_field, H0, 0.0)]
    for s in range(1, n_max + 1):
        sor_varredura_unica(psi, chi_field, H0, 0.0, SOR_OMEGA_PROD)
        res.append(residuo_rms(psi, chi_field, H0, 0.0))
        # piso: sem redução relevante nas últimas 1000 varreduras
        if s >= 2000 and s % 500 == 0 and res[-1] > 0.98 * res[-1001]:
            break
    return psi, np.array(res)


# ----------------------------- métricas -----------------------------
def metricas_campo(psi, chi1):
    Hx_num, _ = reconstruir_H(psi)
    Hx_ana, _, H_in_ana, K = campo_analitico(chi1)
    dx, dy = grade_r()
    r = np.sqrt(dx * dx + dy * dy)

    # campo interno: média no bulk (exclui faixa difusa de ~2W)
    m_bulk = r <= (R0 - FAIXA_EXCLUSAO)
    H_in_num = float(np.nanmean(Hx_num[m_bulk]))
    err_in = abs(H_in_num - H_in_ana) / H_in_ana
    desvio_uniformidade = float(np.nanstd(Hx_num[m_bulk])) / H_in_ana

    # perfil na linha central horizontal (y = CY)
    x_l = np.arange(1, NX - 1)
    perfil_num = Hx_num[CY, 1:-1]
    perfil_ana = Hx_ana[CY, 1:-1]
    m_linha = np.abs(np.abs(x_l - CX) - R0) > FAIXA_EXCLUSAO
    err_linha_rms = float(np.sqrt(np.mean(
        (perfil_num[m_linha] - perfil_ana[m_linha]) ** 2))) / H0

    return {
        "chi1": chi1,
        "K_contraste": K,
        "H_in_analitico": H_in_ana,
        "H_in_numerico": H_in_num,
        "erro_rel_interno": err_in,
        "desvio_uniformidade_interna": desvio_uniformidade,
        "erro_rms_linha_norm_H0": err_linha_rms,
        "x_linha": x_l, "perfil_num": perfil_num, "perfil_ana": perfil_ana,
    }


def fatores_convergencia(res):
    """Fator de redução por varredura e varreduras/década, por regime."""
    rn = res / res[0]
    sw = np.arange(len(rn))

    def primeiro(alvo):
        idx = np.argmax(rn <= alvo)
        return int(idx) if rn[idx] <= alvo else None

    s_dec1 = primeiro(0.1)
    s_dec2 = primeiro(0.01)
    q_dec1 = 0.1 ** (1.0 / s_dec1) if s_dec1 else None
    q_dec2 = (0.1 ** (1.0 / (s_dec2 - s_dec1))
              if (s_dec1 and s_dec2 and s_dec2 > s_dec1) else None)

    # regime assintótico: ajuste log-linear antes do eventual piso
    piso = rn.min()
    acima = np.where(rn > 3.0 * piso)[0]
    s_fim = int(acima[-1]) if len(acima) else len(rn) - 1
    i0, i1 = int(0.5 * s_fim), int(0.95 * s_fim)
    coef = np.polyfit(sw[i0:i1], np.log10(res[i0:i1]), 1)
    q_assint = 10.0 ** coef[0]
    dec_assint = -1.0 / coef[0]

    return {
        "reducao_apos_15_varreduras": float(rn[15]) if len(rn) > 15 else None,
        "reducao_apos_450_varreduras": float(rn[450]) if len(rn) > 450 else None,
        "varreduras_1a_decada": s_dec1,
        "fator_por_varredura_1a_decada": q_dec1,
        "varreduras_2a_decada": (s_dec2 - s_dec1) if (s_dec1 and s_dec2) else None,
        "fator_por_varredura_2a_decada": q_dec2,
        "fator_por_varredura_assintotico": float(q_assint),
        "varreduras_por_decada_assintotico": float(dec_assint),
        "janela_ajuste_assintotico": [i0, i1],
        "coef_ajuste": [float(coef[0]), float(coef[1])],
        "reducao_total": float(rn[-1]),
        "varreduras_executadas": len(rn) - 1,
    }


# ----------------------------- figuras -----------------------------
def figura_perfil(resultados):
    fig, ax = plt.subplots(figsize=(7.4, 4.4))
    for chi1 in CHI_LISTA:
        r = resultados[chi1]
        c, mk = CORES[chi1], MARCAS[chi1]
        ax.plot(r["x_linha"], r["perfil_ana"] / H0, "-", color=c, lw=1.6, zorder=2)
        ax.plot(r["x_linha"][::6], r["perfil_num"][::6] / H0, mk,
                mfc="none", mec=c, ms=4.6, mew=1.1, ls="", zorder=3)
    for xb in (CX - R0, CX + R0):
        ax.axvline(xb, color="#999999", ls="--", lw=0.9, zorder=1)
    ax.set_xlim(CX - 4 * R0, CX + 4 * R0)
    ax.set_xlabel("x (nós da malha)")
    ax.set_ylabel(r"$H_x/H_0$  (linha central $y=c_y$)")
    ax.grid(alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)

    legenda = [Line2D([], [], color=CORES[c1], marker=MARCAS[c1], mfc="none",
                      ls="-", lw=1.6, label=rf"$\chi_1={c1}$") for c1 in CHI_LISTA]
    legenda += [Line2D([], [], color="k", ls="-", lw=1.6, label="analítico (linha)"),
                Line2D([], [], color="k", marker="o", mfc="none", ls="",
                       label="numérico (marcador)")]
    ax.legend(handles=legenda, frameon=False, fontsize=9, ncol=2, loc="upper right")
    ax.set_title("Cilindro magnetizado 2D: perfil de campo, SOR vs analítico", fontsize=11)
    fig.tight_layout()
    caminho = os.path.join(DIR_SAIDA, "fig_perfil_campo.png")
    fig.savefig(caminho, dpi=220)
    plt.close(fig)
    return caminho


def figura_convergencia(res_rep, s_prod, r_prod, fat):
    rn = res_rep / res_rep[0]
    rn_p = r_prod / r_prod[0]
    sw = np.arange(len(rn))

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.8, 4.3), sharey=True)
    for ax, xmax, mk_every in ((a1, 600, 2), (a2, sw[-1], 25)):
        ax.semilogy(sw, rn, "-", color="#0072B2", lw=1.5,
                    label="réplica (resíduo por varredura)")
        ax.semilogy(s_prod, rn_p, "s", mfc="none", mec="#D55E00", ms=4.5, mew=1.0,
                    ls="", markevery=mk_every,
                    label="produção (15 varreduras/chamada)")
        ax.set_xlim(0, xmax)
        ax.set_xlabel("varreduras SOR")
        ax.grid(alpha=0.25, which="both")
        ax.spines[["top", "right"]].set_visible(False)

    # painel esquerdo: marcos de produção (15/chamada e warm-up de 450)
    a1.axvline(15, color="#666666", ls=":", lw=1.0)
    a1.axvline(450, color="#666666", ls="--", lw=1.0)
    a1.text(22, 2e-1, "1 chamada\n(15 varr.)", fontsize=8, color="#444444")
    a1.text(458, 2e-1, "warm-up\n(450 varr.)", fontsize=8, color="#444444")
    a1.set_ylabel("resíduo RMS normalizado")
    a1.set_title("fase inicial", fontsize=10)

    # painel direito: guia do ajuste assintótico
    i0, i1 = fat["janela_ajuste_assintotico"]
    a_c, b_c = fat["coef_ajuste"]
    guia = np.array([i0, i1])
    a2.semilogy(guia, 10.0 ** (b_c + a_c * guia) / res_rep[0], "--", color="k",
                lw=1.2, label="ajuste assintótico")
    a2.set_title("curva completa", fontsize=10)
    a2.legend(frameon=False, fontsize=9, loc="upper right")

    txt = (rf"$q_{{1^a\,d\acute{{e}}c}}={fat['fator_por_varredura_1a_decada']:.3f}$"
           "\n"
           rf"$q_{{assint}}={fat['fator_por_varredura_assintotico']:.4f}$"
           "\n"
           rf"{fat['varreduras_por_decada_assintotico']:.0f} varr./década (assint.)")
    a2.text(0.035, 0.06, txt, transform=a2.transAxes, fontsize=9,
            va="bottom", bbox=dict(fc="white", ec="#cccccc", alpha=0.85))

    fig.suptitle(rf"Convergência do SOR ($\omega={SOR_OMEGA_PROD}$, "
                 rf"cilindro $\chi_1={CHI_REF}$, {NX}$\times${NY})", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    caminho = os.path.join(DIR_SAIDA, "fig_convergencia_sor.png")
    fig.savefig(caminho, dpi=220)
    plt.close(fig)
    return caminho


# ----------------------------- execução -----------------------------
def principal():
    os.makedirs(DIR_SAIDA, exist_ok=True)
    print(f"Convenção B: div(mu_r grad psi_til) = H0.grad(mu_r);  H = H0 - grad(psi_til)")
    print(f"Domínio {NX}x{NY} | R0={R0} | W={W_INT} | H0={H0} | exclusão bulk = {FAIXA_EXCLUSAO} nós\n")

    # ---------- Objetivo 1: varredura de chi_1 com o solver de produção ----------
    resultados = {}
    for chi1 in CHI_LISTA:
        chi_field = campo_chi(chi1)
        psi, hs, hr = resolve_producao(chi_field, SOR_OMEGA_CONV, MAX_CHAMADAS)
        m = metricas_campo(psi, chi1)
        m["reducao_residuo_obj1"] = float(hr[-1] / hr[0])
        m["varreduras_obj1"] = int(hs[-1])
        resultados[chi1] = m
        print(f"chi1={chi1:4.1f} | H_in/H0 num={m['H_in_numerico']/H0:.5f} "
              f"ana={m['H_in_analitico']/H0:.5f} | erro={100*m['erro_rel_interno']:.3f}% "
              f"| linha(RMS/H0)={100*m['erro_rms_linha_norm_H0']:.3f}% "
              f"| res/res0={m['reducao_residuo_obj1']:.1e} em {m['varreduras_obj1']} varr.")

    # ---------- Objetivo 2: convergência com omega de produção (chi_ref) ----------
    print("\nEstudo de convergência (omega = %.2f, chi1 = %.1f)..." % (SOR_OMEGA_PROD, CHI_REF))
    chi_ref = campo_chi(CHI_REF)
    psi_rep, res_rep = estudo_convergencia_replica(chi_ref, N_SWEEPS_ESTUDO)
    n_chamadas = (len(res_rep) - 1) // 15
    psi_prod, s_prod, r_prod = resolve_producao(
        chi_ref, SOR_OMEGA_PROD, n_chamadas, para_por_estagnacao=False)

    fat = fatores_convergencia(res_rep)

    # equivalência réplica x produção (campo é invariante de calibre: remove média)
    d_rep = psi_rep - psi_rep.mean()
    d_pro = psi_prod - psi_prod.mean()
    escala = np.abs(d_pro).max()
    fat["dif_max_replica_vs_producao"] = float(np.abs(d_rep - d_pro).max() / escala)

    print(f"  redução após 15 varr.  : {fat['reducao_apos_15_varreduras']:.3e}")
    print(f"  redução após 450 varr. : {fat['reducao_apos_450_varreduras']:.3e}")
    print(f"  1a década: {fat['varreduras_1a_decada']} varr. "
          f"(q={fat['fator_por_varredura_1a_decada']:.3f}/varr.)")
    if fat["fator_por_varredura_2a_decada"]:
        print(f"  2a década: {fat['varreduras_2a_decada']} varr. "
              f"(q={fat['fator_por_varredura_2a_decada']:.3f}/varr.)")
    print(f"  assintótico: q={fat['fator_por_varredura_assintotico']:.4f}/varr. "
          f"-> {fat['varreduras_por_decada_assintotico']:.0f} varr./década")
    print(f"  redução total: {fat['reducao_total']:.1e} em {fat['varreduras_executadas']} varr.")
    print(f"  réplica vs produção (mesmo nº de varr.): dif. máx. relativa = "
          f"{fat['dif_max_replica_vs_producao']:.2e}")

    # ---------- figuras e relatório ----------
    f1 = figura_perfil(resultados)
    f2 = figura_convergencia(res_rep, s_prod, r_prod, fat)

    relatorio = {
        "convencao": "B (perturbacao): div(mu_r grad psi_til)=H0.grad(mu_r); H=H0-grad(psi_til)",
        "parametros": {"NX": NX, "NY": NY, "R0": R0, "W": W_INT, "H0": H0,
                       "chi_lista": CHI_LISTA, "chi_ref": CHI_REF,
                       "sor_omega_producao": SOR_OMEGA_PROD,
                       "sor_omega_convergencia_obj1": SOR_OMEGA_CONV,
                       "faixa_exclusao_bulk": FAIXA_EXCLUSAO},
        "objetivo1_cilindro": {
            str(c): {k: v for k, v in resultados[c].items()
                     if not isinstance(v, np.ndarray)} for c in CHI_LISTA},
        "objetivo2_convergencia": fat,
        "figuras": [os.path.relpath(f1, RAIZ), os.path.relpath(f2, RAIZ)],
    }
    caminho_json = os.path.join(DIR_SAIDA, "resultados_validacao_poisson.json")
    with open(caminho_json, "w", encoding="utf-8") as arq:
        json.dump(relatorio, arq, indent=2, ensure_ascii=False)

    print(f"\nFiguras : {f1}\n          {f2}")
    print(f"Relatório: {caminho_json}")


if __name__ == "__main__":
    principal()
