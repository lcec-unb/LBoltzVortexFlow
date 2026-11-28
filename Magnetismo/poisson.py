import numpy as np
from numba import njit, prange


@njit(parallel=True, cache=True)
def solve_poisson_magnetic(psi_tilde, chi_field, Hx_fundo, Hy_fundo, sor_omega):
    # Hx_fundo, Hy_fundo: campos de fundo (ny,nx). Uniforme = array constante;
    # ima real (nao-uniforme) = Magnetismo.campo_ima. Indexados por no [y,x].
    ny, nx = psi_tilde.shape

    # Iterações do Solver SOR para a PERTURBAÇÃO (Estritamente periódica em Y)
    for _ in range(15):
        for y in prange(ny):
            # Índices topológicos periódicos no eixo Y
            yp = (y + 1) % ny
            ym = (y - 1 + ny) % ny

            for x in range(1, nx - 1):
                # Interpolação aritmética das permeabilidades nas interfaces das células
                mu_E = 1.0 + 0.5 * (chi_field[y, x + 1] + chi_field[y, x])
                mu_W = 1.0 + 0.5 * (chi_field[y, x] + chi_field[y, x - 1])
                mu_N = 1.0 + 0.5 * (chi_field[yp, x] + chi_field[y, x])
                mu_S = 1.0 + 0.5 * (chi_field[ym, x] + chi_field[y, x])

                denom = mu_E + mu_W + mu_N + mu_S

                # Termo fonte dinâmico: Interação do campo macroscópico com o gradiente de fase
                rhs = Hx_fundo[y, x] * (mu_E - mu_W) + Hy_fundo[y, x] * (mu_N - mu_S)

                if denom > 1e-12:
                    psi_new = (mu_E * psi_tilde[y, x + 1] + mu_W * psi_tilde[y, x - 1] +
                               mu_N * psi_tilde[yp, x] + mu_S * psi_tilde[ym, x] - rhs) / denom

                    psi_tilde[y, x] = (1.0 - sor_omega) * psi_tilde[y, x] + sor_omega * psi_new

        # ---------------------------------------------------------------------
        # Contorno em X. O par abaixo é o que torna o problema BEM-POSTO; a
        # versão antiga (Neumann homogêneo nas DUAS faces) forçava H_x = H0 dos
        # dois lados, o que é incompatível com B = mu*H contínuo quando
        # chi_inlet != chi_outlet: o RHS violava a condição de compatibilidade
        # de Neumann puro (integral(RHS) = H0*ny*(chi_out - chi_in) != 0), o
        # SOR divergia (psi_medio crescia linearmente e sem limite) e B_x
        # saltava ~50-100% através da interface. Só afetava H_ANGLE=0; no ramo
        # tangencial Hx_fundo=0 e as duas formas coincidem.
        #
        # Neumann FÍSICO nas duas faces: B_x contínuo exige H = H0/(1+chi)
        # dentro do meio de suscetibilidade chi, logo
        #   d(psi)/dx = H0 - H0/(1+chi) = H0*chi/(1+chi).
        # Isso restaura a COMPATIBILIDADE do problema de Neumann:
        #   fluxo total = ny*H0*(chi_out - chi_in) = ny*H0*(mu_out - mu_in)
        #               = integral(RHS)   -> consistente.
        # O sistema segue singular (o espaço nulo é a constante), mas agora é
        # CONSISTENTE: o SOR converge a menos de uma constante, cujo gradiente
        # — a única coisa com significado físico — é exato.
        # Com chi = 0 nas fronteiras (ex.: cilindro imerso) o fluxo zera e a
        # expressão recai no Neumann homogêneo original.
        for y in prange(ny):
            chi_in = chi_field[y, 0]
            chi_out = chi_field[y, nx - 1]
            fluxo_in = Hx_fundo[y, 0] * chi_in / (1.0 + chi_in)
            fluxo_out = Hx_fundo[y, nx - 1] * chi_out / (1.0 + chi_out)
            psi_tilde[y, 0] = psi_tilde[y, 1] - fluxo_in
            psi_tilde[y, nx - 1] = psi_tilde[y, nx - 2] + fluxo_out

    return psi_tilde