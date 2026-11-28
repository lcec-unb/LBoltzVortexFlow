import numpy as np
from numba import njit, prange

W = np.array([4 / 9, 1 / 9, 1 / 9, 1 / 9, 1 / 9, 1 / 36, 1 / 36, 1 / 36, 1 / 36], dtype=np.float64)
CX = np.array([0, 1, 0, -1, 0, 1, -1, -1, 1], dtype=np.int32)
CY = np.array([0, 0, 1, 0, -1, 1, 1, -1, -1], dtype=np.int32)


@njit(parallel=True, cache=True)
def lbm_step(f_in, f_out, phi, psi, rho, u_x, u_y, chi, K_field, Fx, Fy,
             tau_in, tau_out, u_inlet, beta, kappa, is_periodic, Hx_fundo, Hy_fundo,
             visc_linear):
    ny, nx, _ = f_in.shape

    # 1. Cálculo de Forças Externas
    for y in prange(ny):
        yp = (y + 1) % ny
        ym = (y - 1 + ny) % ny
        for x in range(nx):
            if is_periodic:
                xp = (x + 1) % nx
                xm = (x - 1 + nx) % nx
            else:
                if x == 0 or x == nx - 1: continue
                xp, xm = x + 1, x - 1

            # Forças Capilares (Cahn-Hilliard)
            dx_phi = 0.5 * (phi[y, xp] - phi[y, xm])
            dy_phi = 0.5 * (phi[yp, x] - phi[ym, x])
            lap_phi = (phi[y, xp] + phi[y, xm] + phi[yp, x] + phi[ym, x] - 4.0 * phi[y, x])
            mu_c = 4.0 * beta * phi[y, x] * (phi[y, x] ** 2 - 1.0) - kappa * lap_phi

            Fx[y, x] = mu_c * dx_phi
            Fy[y, x] = mu_c * dy_phi

            # Reconstrução do Campo Total de Maxwell: H_total = H_fundo - grad(psi_tilde)
            # Hx_fundo, Hy_fundo sao campos (ny,nx): uniforme=const, ima real=nao-uniforme
            hx = Hx_fundo[y, x] - 0.5 * (psi[y, xp] - psi[y, xm])
            hy = Hy_fundo[y, x] - 0.5 * (psi[yp, x] - psi[ym, x])

            # Gradiente da Suscetibilidade Magnética na interface
            dchi_dx = 0.5 * (chi[y, xp] - chi[y, xm])
            dchi_dy = 0.5 * (chi[yp, x] - chi[ym, x])

            # Quadrado do módulo do campo magnético total
            H_sq = hx ** 2 + hy ** 2

            # Força de corpo magnética real: Divergente do Tensor de Maxwell
            Fx[y, x] += -0.5 * H_sq * dchi_dx
            Fy[y, x] += -0.5 * H_sq * dchi_dy

    # 2. Colisão e Streaming
    nu_in = (tau_in - 0.5) / 3.0
    nu_out = (tau_out - 0.5) / 3.0

    for y in prange(ny):
        for x in range(nx):
            S_inv = (phi[y, x] + 1.0) * 0.5
            S_res = 1.0 - S_inv
            if visc_linear:
                nu_eff = S_inv * nu_in + S_res * nu_out
                tau = 3.0 * nu_eff + 0.5
            else:
                inv_nu_eff = S_inv / nu_in + S_res / nu_out
                tau = 3.0 / inv_nu_eff + 0.5
            omega = 1.0 / tau

            kr_inv = max(S_inv, 1e-6)
            kr_res = max(S_res, 1e-6)
            lambda_total = (kr_inv / nu_in) + (kr_res / nu_out)
            sigma_drag = 1.0 / (K_field[y, x] * lambda_total)

            rho_l, ux_l, uy_l = 0.0, 0.0, 0.0
            for i in range(9):
                rho_l += f_in[y, x, i]
                ux_l += f_in[y, x, i] * CX[i]
                uy_l += f_in[y, x, i] * CY[i]

            ux_star = (ux_l + 0.5 * Fx[y, x]) / rho_l
            uy_star = (uy_l + 0.5 * Fy[y, x]) / rho_l

            ux_phys = ux_star / (1.0 + 0.5 * sigma_drag)
            uy_phys = uy_star / (1.0 + 0.5 * sigma_drag)

            rho[y, x], u_x[y, x], u_y[y, x] = rho_l, ux_phys, uy_phys
            u_sq = ux_phys ** 2 + uy_phys ** 2

            Fx_total = Fx[y, x] - (sigma_drag * rho_l * ux_phys)
            Fy_total = Fy[y, x] - (sigma_drag * rho_l * uy_phys)

            for i in range(9):
                cu = CX[i] * ux_phys + CY[i] * uy_phys
                feq = W[i] * rho_l * (1.0 + 3.0 * cu + 4.5 * cu ** 2 - 1.5 * u_sq)

                term1 = (CX[i] - ux_phys) * Fx_total + (CY[i] - uy_phys) * Fy_total
                term2 = cu * (CX[i] * Fx_total + CY[i] * Fy_total)
                Si = W[i] * (1.0 - 0.5 * omega) * (3.0 * term1 + 9.0 * term2)

                f_val = f_in[y, x, i] * (1.0 - omega) + omega * feq + Si

                be_y = (y + CY[i] + ny) % ny
                if is_periodic:
                    be_x = (x + CX[i] + nx) % nx
                    f_out[be_y, be_x, i] = f_val
                else:
                    be_x = x + CX[i]
                    if 0 <= be_x < nx:
                        f_out[be_y, be_x, i] = f_val

    # 3. Condições de Fronteira Abertas
    if not is_periodic:
        for y in prange(ny):
            rho_out = 1.0
            ux_out = -1.0 + (f_out[y, nx - 1, 0] + f_out[y, nx - 1, 2] + f_out[y, nx - 1, 4] +
                             2.0 * (f_out[y, nx - 1, 1] + f_out[y, nx - 1, 5] + f_out[y, nx - 1, 8])) / rho_out

            f_out[y, nx - 1, 3] = f_out[y, nx - 1, 1] - (2.0 / 3.0) * rho_out * ux_out
            f_out[y, nx - 1, 6] = f_out[y, nx - 1, 8] - 0.5 * (f_out[y, nx - 1, 2] - f_out[y, nx - 1, 4]) - (
                    1.0 / 6.0) * rho_out * ux_out
            f_out[y, nx - 1, 7] = f_out[y, nx - 1, 5] + 0.5 * (f_out[y, nx - 1, 2] - f_out[y, nx - 1, 4]) - (
                    1.0 / 6.0) * rho_out * ux_out

            rho_in = (1.0 / (1.0 - u_inlet)) * (
                    f_out[y, 0, 0] + f_out[y, 0, 2] + f_out[y, 0, 4] +
                    2.0 * (f_out[y, 0, 3] + f_out[y, 0, 6] + f_out[y, 0, 7])
            )
            f_out[y, 0, 1] = f_out[y, 0, 3] + (2.0 / 3.0) * rho_in * u_inlet
            f_out[y, 0, 5] = f_out[y, 0, 7] - 0.5 * (f_out[y, 0, 2] - f_out[y, 0, 4]) + (1.0 / 6.0) * rho_in * u_inlet
            f_out[y, 0, 8] = f_out[y, 0, 6] + 0.5 * (f_out[y, 0, 2] - f_out[y, 0, 4]) + (1.0 / 6.0) * rho_in * u_inlet

    return f_out, rho, u_x, u_y