# gpu/kernels_gpu.py
# Port CUDA (Numba) dos kernels de CPU. A física e a ordem das operações
# espelham lbm/lbm.py, cahn_hilliard/cahn_hilliard.py e Magnetismo/poisson.py,
# com três diferenças estruturais:
#   1. Layout das populações: f[i, y, x] (SoA) em vez de f[y, x, i] — acesso
#      coalescido na GPU (threads vizinhas em x leem endereços contíguos).
#   2. Poisson: SOR vira red-black (xadrez) — Gauss-Seidel é sequencial e não
#      paraleliza em GPU. Ao contrário do prange caótico da CPU, o red-black
#      é determinístico (ver gpu/valida_gpu.py).
#   3. Precisão parametrizada: os kernels são gerados por _criar_kernels(real)
#      para float64 E float32. Literais Python dentro de kernel numba são
#      float64 e promoveriam contas f32->f64 (matando o ganho na GeForce, cujo
#      FP64 é 1/64 do FP32); por isso TODA constante real é um escalar tipado
#      capturado por closure (R05, R1, ...) e os escalares de host são
#      convertidos ao dtype dos campos nos wrappers públicos.
# Os wrappers públicos (lbm_step_gpu, cahn_hilliard_substep_gpu,
# solve_poisson_magnetic_gpu, calcula_chi) despacham pelo dtype dos arrays.
import numpy as np
from numba import cuda
from types import SimpleNamespace

# Bloco 2D: threadIdx.x percorre x (dimensão contígua da memória row-major)
TPB_2D = (32, 8)
TPB_1D = 128


def grade_2d(ny, nx):
    bx = (nx + TPB_2D[0] - 1) // TPB_2D[0]
    by = (ny + TPB_2D[1] - 1) // TPB_2D[1]
    return (bx, by), TPB_2D


def grade_1d(n):
    return ((n + TPB_1D - 1) // TPB_1D,), (TPB_1D,)


# =============================================================================
# Diagnóstico de massa: soma com ACUMULAÇÃO SEMPRE EM FLOAT64 (mesmo para
# campos f32), via laço grid-stride + atomic add. Uma redução ingênua em f32
# de ~2M células teria ruído ~1e-6 relativo e mascararia deriva real de massa.
# =============================================================================
@cuda.jit
def _kernel_zera(res):
    res[0] = 0.0


@cuda.jit
def _kernel_soma(arr, res):
    i = cuda.grid(1)
    passo = cuda.gridsize(1)
    acc = 0.0  # float64 por construção
    for k in range(i, arr.shape[0], passo):
        acc += arr[k]
    cuda.atomic.add(res, 0, acc)


def soma_dispositivo(arr_flat, buf_f8):
    """Soma de um array device 1D; buf_f8 é um device array float64 de tamanho 1
    (alocado uma vez pelo chamador e reusado)."""
    _kernel_zera[1, 1](buf_f8)
    _kernel_soma[(256,), (256,)](arr_flat, buf_f8)
    return float(buf_f8.copy_to_host()[0])


# =============================================================================
# Fábrica de kernels por precisão
# =============================================================================
def _criar_kernels(real):
    # Constantes reais tipadas (ver nota de precisão no topo do arquivo)
    R0 = real(0.0)
    R05 = real(0.5)
    R1 = real(1.0)
    R2 = real(2.0)
    R3 = real(3.0)
    R4 = real(4.0)
    R45 = real(4.5)
    R15 = real(1.5)
    R9 = real(9.0)
    R23 = real(2.0 / 3.0)
    R16 = real(1.0 / 6.0)
    EPS_KR = real(1e-6)
    EPS_DEN = real(1e-12)

    # Tensores D2Q9: versão real (aritmética) e inteira (deslocamentos de índice)
    W = np.array([4 / 9, 1 / 9, 1 / 9, 1 / 9, 1 / 9,
                  1 / 36, 1 / 36, 1 / 36, 1 / 36], dtype=real)
    CXF = np.array([0, 1, 0, -1, 0, 1, -1, -1, 1], dtype=real)
    CYF = np.array([0, 0, 1, 0, -1, 1, 1, -1, -1], dtype=real)
    CXI = np.array([0, 1, 0, -1, 0, 1, -1, -1, 1], dtype=np.int32)
    CYI = np.array([0, 0, 1, 0, -1, 1, 1, -1, -1], dtype=np.int32)

    # --- Suscetibilidade: chi = clip((phi+1)/2, 0, 1) * CHI_MAX ---
    @cuda.jit
    def kernel_chi(phi, chi, chi_max):
        x, y = cuda.grid(2)
        ny, nx = phi.shape
        if y >= ny or x >= nx:
            return
        s = (phi[y, x] + R1) * R05
        if s < R0:
            s = R0
        elif s > R1:
            s = R1
        chi[y, x] = s * chi_max

    # --- Cahn-Hilliard ---
    @cuda.jit
    def kernel_ch_contorno_phi(phi):
        y = cuda.grid(1)
        ny, nx = phi.shape
        if y < ny:
            phi[y, 0] = R1
            phi[y, nx - 1] = phi[y, nx - 2]

    @cuda.jit
    def kernel_ch_contorno_mu(mu):
        y = cuda.grid(1)
        ny, nx = mu.shape
        if y < ny:
            mu[y, 0] = mu[y, 1]
            mu[y, nx - 1] = mu[y, nx - 2]

    @cuda.jit
    def kernel_ch_potencial(phi_in, mu, beta, kappa, is_periodic):
        x, y = cuda.grid(2)
        ny, nx = phi_in.shape
        if y >= ny or x >= nx:
            return
        yp = (y + 1) % ny
        ym = (y - 1 + ny) % ny
        if is_periodic:
            xp = (x + 1) % nx
            xm = (x - 1 + nx) % nx
        else:
            if x == 0 or x == nx - 1:
                return
            xp, xm = x + 1, x - 1

        lap_phi = (phi_in[y, xp] + phi_in[y, xm] +
                   phi_in[yp, x] + phi_in[ym, x] - R4 * phi_in[y, x])
        mu[y, x] = R4 * beta * phi_in[y, x] * (phi_in[y, x] ** 2 - R1) - kappa * lap_phi

    @cuda.jit
    def kernel_ch_evolucao(phi_in, phi_out, mu, u_x, u_y, dt_ch, m_mobility, is_periodic):
        x, y = cuda.grid(2)
        ny, nx = phi_in.shape
        if y >= ny or x >= nx:
            return
        yp = (y + 1) % ny
        ym = (y - 1 + ny) % ny
        if is_periodic:
            xp = (x + 1) % nx
            xm = (x - 1 + nx) % nx
        else:
            if x == 0 or x == nx - 1:
                return
            xp, xm = x + 1, x - 1

        lap_mu = (mu[y, xp] + mu[y, xm] + mu[yp, x] + mu[ym, x] - R4 * mu[y, x])
        dphi_dx = R05 * (phi_in[y, xp] - phi_in[y, xm])
        dphi_dy = R05 * (phi_in[yp, x] - phi_in[ym, x])

        advec = u_x[y, x] * dphi_dx + u_y[y, x] * dphi_dy
        novo_phi = phi_in[y, x] + dt_ch * (m_mobility * lap_mu - advec)

        if novo_phi > R1:
            novo_phi = R1
        elif novo_phi < -R1:
            novo_phi = -R1

        phi_out[y, x] = novo_phi

    # --- Poisson magnético (SOR red-black) ---
    @cuda.jit
    def kernel_poisson_rb(psi_tilde, chi_field, Hx_fundo, Hy_fundo, sor_omega, cor):
        x, y = cuda.grid(2)
        ny, nx = psi_tilde.shape
        if y >= ny or x < 1 or x >= nx - 1:
            return
        if (x + y) % 2 != cor:
            return

        yp = (y + 1) % ny
        ym = (y - 1 + ny) % ny

        mu_E = R1 + R05 * (chi_field[y, x + 1] + chi_field[y, x])
        mu_W = R1 + R05 * (chi_field[y, x] + chi_field[y, x - 1])
        mu_N = R1 + R05 * (chi_field[yp, x] + chi_field[y, x])
        mu_S = R1 + R05 * (chi_field[ym, x] + chi_field[y, x])

        denom = mu_E + mu_W + mu_N + mu_S
        rhs = Hx_fundo[y, x] * (mu_E - mu_W) + Hy_fundo[y, x] * (mu_N - mu_S)

        if denom > EPS_DEN:
            psi_new = (mu_E * psi_tilde[y, x + 1] + mu_W * psi_tilde[y, x - 1] +
                       mu_N * psi_tilde[yp, x] + mu_S * psi_tilde[ym, x] - rhs) / denom
            psi_tilde[y, x] = (R1 - sor_omega) * psi_tilde[y, x] + sor_omega * psi_new

    # Contorno em X: espelha Magnetismo/poisson.py — Neumann físico
    # H0*chi/(1+chi) nas duas faces, que mantém B_x contínuo e restaura a
    # compatibilidade do problema. Ver a justificativa na versão CPU.
    @cuda.jit
    def kernel_poisson_neumann(psi_tilde, chi_field, Hx_fundo):
        y = cuda.grid(1)
        ny, nx = psi_tilde.shape
        if y < ny:
            chi_in = chi_field[y, 0]
            chi_out = chi_field[y, nx - 1]
            fluxo_in = Hx_fundo[y, 0] * chi_in / (R1 + chi_in)
            fluxo_out = Hx_fundo[y, nx - 1] * chi_out / (R1 + chi_out)
            psi_tilde[y, 0] = psi_tilde[y, 1] - fluxo_in
            psi_tilde[y, nx - 1] = psi_tilde[y, nx - 2] + fluxo_out

    # --- LBM D2Q9 ---
    @cuda.jit
    def kernel_lbm_forcas(phi, psi, chi, Fx, Fy, beta, kappa,
                          Hx_fundo, Hy_fundo, is_periodic):
        x, y = cuda.grid(2)
        ny, nx = phi.shape
        if y >= ny or x >= nx:
            return
        yp = (y + 1) % ny
        ym = (y - 1 + ny) % ny
        if is_periodic:
            xp = (x + 1) % nx
            xm = (x - 1 + nx) % nx
        else:
            if x == 0 or x == nx - 1:
                return
            xp, xm = x + 1, x - 1

        # Forças Capilares (Cahn-Hilliard)
        dx_phi = R05 * (phi[y, xp] - phi[y, xm])
        dy_phi = R05 * (phi[yp, x] - phi[ym, x])
        lap_phi = (phi[y, xp] + phi[y, xm] + phi[yp, x] + phi[ym, x] - R4 * phi[y, x])
        mu_c = R4 * beta * phi[y, x] * (phi[y, x] ** 2 - R1) - kappa * lap_phi

        fx = mu_c * dx_phi
        fy = mu_c * dy_phi

        # Campo total de Maxwell: H_total = H_fundo - grad(psi_tilde)
        hx = Hx_fundo[y, x] - R05 * (psi[y, xp] - psi[y, xm])
        hy = Hy_fundo[y, x] - R05 * (psi[yp, x] - psi[ym, x])

        dchi_dx = R05 * (chi[y, xp] - chi[y, xm])
        dchi_dy = R05 * (chi[yp, x] - chi[ym, x])
        H_sq = hx ** 2 + hy ** 2

        Fx[y, x] = fx - R05 * H_sq * dchi_dx
        Fy[y, x] = fy - R05 * H_sq * dchi_dy

    @cuda.jit
    def kernel_lbm_colisao_streaming(f_in, f_out, phi, rho, u_x, u_y, K_field, Fx, Fy,
                                     nu_in, nu_out, is_periodic, visc_linear):
        x, y = cuda.grid(2)
        _, ny, nx = f_in.shape
        if y >= ny or x >= nx:
            return

        S_inv = (phi[y, x] + R1) * R05
        S_res = R1 - S_inv
        if visc_linear:
            nu_eff = S_inv * nu_in + S_res * nu_out
            tau = R3 * nu_eff + R05
        else:
            inv_nu_eff = S_inv / nu_in + S_res / nu_out
            tau = R3 / inv_nu_eff + R05
        omega = R1 / tau

        kr_inv = max(S_inv, EPS_KR)
        kr_res = max(S_res, EPS_KR)
        lambda_total = (kr_inv / nu_in) + (kr_res / nu_out)
        sigma_drag = R1 / (K_field[y, x] * lambda_total)

        rho_l, ux_l, uy_l = R0, R0, R0
        for i in range(9):
            val = f_in[i, y, x]
            rho_l += val
            ux_l += val * CXF[i]
            uy_l += val * CYF[i]

        ux_star = (ux_l + R05 * Fx[y, x]) / rho_l
        uy_star = (uy_l + R05 * Fy[y, x]) / rho_l

        ux_phys = ux_star / (R1 + R05 * sigma_drag)
        uy_phys = uy_star / (R1 + R05 * sigma_drag)

        rho[y, x] = rho_l
        u_x[y, x] = ux_phys
        u_y[y, x] = uy_phys
        u_sq = ux_phys ** 2 + uy_phys ** 2

        Fx_total = Fx[y, x] - (sigma_drag * rho_l * ux_phys)
        Fy_total = Fy[y, x] - (sigma_drag * rho_l * uy_phys)

        for i in range(9):
            cu = CXF[i] * ux_phys + CYF[i] * uy_phys
            feq = W[i] * rho_l * (R1 + R3 * cu + R45 * cu ** 2 - R15 * u_sq)

            term1 = (CXF[i] - ux_phys) * Fx_total + (CYF[i] - uy_phys) * Fy_total
            term2 = cu * (CXF[i] * Fx_total + CYF[i] * Fy_total)
            Si = W[i] * (R1 - R05 * omega) * (R3 * term1 + R9 * term2)

            f_val = f_in[i, y, x] * (R1 - omega) + omega * feq + Si

            be_y = (y + CYI[i] + ny) % ny
            if is_periodic:
                be_x = (x + CXI[i] + nx) % nx
                f_out[i, be_y, be_x] = f_val
            else:
                be_x = x + CXI[i]
                if 0 <= be_x < nx:
                    f_out[i, be_y, be_x] = f_val

    @cuda.jit
    def kernel_lbm_zou_he(f_out, u_inlet):
        y = cuda.grid(1)
        _, ny, nx = f_out.shape
        if y >= ny:
            return

        # Outlet (pressão): rho ancorado em 1.0
        rho_out = R1
        ux_out = -R1 + (f_out[0, y, nx - 1] + f_out[2, y, nx - 1] + f_out[4, y, nx - 1] +
                        R2 * (f_out[1, y, nx - 1] + f_out[5, y, nx - 1] + f_out[8, y, nx - 1])) / rho_out

        f_out[3, y, nx - 1] = f_out[1, y, nx - 1] - R23 * rho_out * ux_out
        f_out[6, y, nx - 1] = f_out[8, y, nx - 1] - R05 * (f_out[2, y, nx - 1] - f_out[4, y, nx - 1]) - \
            R16 * rho_out * ux_out
        f_out[7, y, nx - 1] = f_out[5, y, nx - 1] + R05 * (f_out[2, y, nx - 1] - f_out[4, y, nx - 1]) - \
            R16 * rho_out * ux_out

        # Inlet (velocidade)
        rho_in = (R1 / (R1 - u_inlet)) * (
                f_out[0, y, 0] + f_out[2, y, 0] + f_out[4, y, 0] +
                R2 * (f_out[3, y, 0] + f_out[6, y, 0] + f_out[7, y, 0])
        )
        f_out[1, y, 0] = f_out[3, y, 0] + R23 * rho_in * u_inlet
        f_out[5, y, 0] = f_out[7, y, 0] - R05 * (f_out[2, y, 0] - f_out[4, y, 0]) + R16 * rho_in * u_inlet
        f_out[8, y, 0] = f_out[6, y, 0] + R05 * (f_out[2, y, 0] - f_out[4, y, 0]) + R16 * rho_in * u_inlet

    return SimpleNamespace(
        chi=kernel_chi,
        ch_contorno_phi=kernel_ch_contorno_phi,
        ch_contorno_mu=kernel_ch_contorno_mu,
        ch_potencial=kernel_ch_potencial,
        ch_evolucao=kernel_ch_evolucao,
        poisson_rb=kernel_poisson_rb,
        poisson_neumann=kernel_poisson_neumann,
        lbm_forcas=kernel_lbm_forcas,
        lbm_colisao_streaming=kernel_lbm_colisao_streaming,
        lbm_zou_he=kernel_lbm_zou_he,
    )


# Instanciação por dtype (a compilação JIT é preguiçosa: só na primeira chamada)
_KERNELS = {
    np.dtype(np.float64): _criar_kernels(np.float64),
    np.dtype(np.float32): _criar_kernels(np.float32),
}


def _kset(arr):
    return _KERNELS[np.dtype(arr.dtype)], np.dtype(arr.dtype).type


# =============================================================================
# Wrappers públicos (despacham pelo dtype dos campos e tipam os escalares)
# =============================================================================
def calcula_chi(phi, chi, chi_max):
    K, real = _kset(phi)
    ny, nx = phi.shape
    b2, t2 = grade_2d(ny, nx)
    K.chi[b2, t2](phi, chi, real(chi_max))


def cahn_hilliard_substep_gpu(phi_in, phi_out, mu, u_x, u_y,
                              beta, kappa, dt_ch, m_mobility, is_periodic):
    K, real = _kset(phi_in)
    ny, nx = phi_in.shape
    b2, t2 = grade_2d(ny, nx)
    b1, t1 = grade_1d(ny)
    beta, kappa = real(beta), real(kappa)
    dt_ch, m_mobility = real(dt_ch), real(m_mobility)

    if not is_periodic:
        K.ch_contorno_phi[b1, t1](phi_in)
    K.ch_potencial[b2, t2](phi_in, mu, beta, kappa, is_periodic)
    if not is_periodic:
        K.ch_contorno_mu[b1, t1](mu)
    K.ch_evolucao[b2, t2](phi_in, phi_out, mu, u_x, u_y, dt_ch, m_mobility, is_periodic)
    if not is_periodic:
        K.ch_contorno_phi[b1, t1](phi_out)


def solve_poisson_magnetic_gpu(psi_tilde, chi_field, Hx_fundo, Hy_fundo, sor_omega,
                               n_varreduras=15):
    K, real = _kset(psi_tilde)
    ny, nx = psi_tilde.shape
    b2, t2 = grade_2d(ny, nx)
    b1, t1 = grade_1d(ny)
    # Hx_fundo, Hy_fundo ja sao device arrays (dtype real); so o escalar sor_omega e tipado
    sor_omega = real(sor_omega)

    for _ in range(n_varreduras):
        K.poisson_rb[b2, t2](psi_tilde, chi_field, Hx_fundo, Hy_fundo, sor_omega, 0)
        K.poisson_rb[b2, t2](psi_tilde, chi_field, Hx_fundo, Hy_fundo, sor_omega, 1)
        K.poisson_neumann[b1, t1](psi_tilde, chi_field, Hx_fundo)
    return psi_tilde


def lbm_step_gpu(f_in, f_out, phi, psi, rho, u_x, u_y, chi, K_field, Fx, Fy,
                 tau_in, tau_out, u_inlet, beta, kappa, is_periodic,
                 Hx_fundo, Hy_fundo, visc_linear):
    K, real = _kset(phi)
    _, ny, nx = f_in.shape
    b2, t2 = grade_2d(ny, nx)
    b1, t1 = grade_1d(ny)

    nu_in = real((tau_in - 0.5) / 3.0)
    nu_out = real((tau_out - 0.5) / 3.0)
    beta, kappa = real(beta), real(kappa)
    # Hx_fundo, Hy_fundo ja sao device arrays (dtype real)
    u_inlet = real(u_inlet)

    K.lbm_forcas[b2, t2](phi, psi, chi, Fx, Fy, beta, kappa,
                         Hx_fundo, Hy_fundo, is_periodic)
    K.lbm_colisao_streaming[b2, t2](f_in, f_out, phi, rho, u_x, u_y, K_field,
                                    Fx, Fy, nu_in, nu_out, is_periodic, visc_linear)
    if not is_periodic:
        K.lbm_zou_he[b1, t1](f_out, u_inlet)
