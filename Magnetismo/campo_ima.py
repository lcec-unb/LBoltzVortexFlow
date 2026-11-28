# Magnetismo/campo_ima.py
"""Campo de fundo de um IMA REAL (nao-uniforme), pelas formulas de McCaig
(Permanent Magnets in Theory and Practice, Eqs. 6.11-6.13).

Substitui o campo de fundo UNIFORME (H0*cos, H0*sin) por um campo espacial
Hx_fundo[y,x], Hy_fundo[y,x] de um ima de barra colocado perto do dominio.
O `H0` do caso passa a ser a MAGNITUDE-ALVO |H| no centro da interface
(x=X_CENTER, y=NY/2): calibro a polarizacao J p/ bater esse alvo, entao o
campo perto da interface ~ H0 porem nao-uniforme (irradia do ima).

Uso no caso (casos.json): "CAMPO_IMA": true, "IMA_ORIENT": "normal"|"tangencial".
Geometria "ima perto" default; ajustavel por IMA_DIST/IMA_A/IMA_L.
"""
import numpy as np


def _R(Y, X, Z):
    return np.sqrt(Y * Y + X * X + Z * Z)


def _face(X, Y, Z, a, b):
    """Campo (Hx,Hy,Hz)/[J/(4 pi)] de UMA face carregada [-a,a]x[-b,b] em z_f=0
    (McCaig 6.11-6.13). X,Y,Z sao arrays broadcastaveis."""
    eps = 1e-9
    Hx = np.log(((Y + b) + _R(Y + b, X - a, Z) + eps) / ((Y - b) + _R(Y - b, X - a, Z) + eps)
                * ((Y - b) + _R(Y - b, X + a, Z) + eps) / ((Y + b) + _R(Y + b, X + a, Z) + eps))
    Hy = np.log(((X + a) + _R(Y - b, X + a, Z) + eps) / ((X - a) + _R(Y - b, X - a, Z) + eps)
                * ((X - a) + _R(Y + b, X - a, Z) + eps) / ((X + a) + _R(Y + b, X + a, Z) + eps))
    z = Z + eps
    Hz = (np.arctan((X + a) * (Y + b) / (z * _R(Y + b, X + a, Z)))
          + np.arctan((X - a) * (Y - b) / (z * _R(Y - b, X - a, Z)))
          - np.arctan((X + a) * (Y - b) / (z * _R(Y - b, X + a, Z)))
          - np.arctan((X - a) * (Y + b) / (z * _R(Y + b, X - a, Z))))
    return Hx, Hy, Hz


def _barra(X, Y, Z, a, b, L):
    """Ima de barra magnetizado ao longo de z_f: faces +J (z=+L/2) e -J (z=-L/2)."""
    hxp, hyp, hzp = _face(X, Y, Z - L / 2.0, a, b)
    hxn, hyn, hzn = _face(X, Y, Z + L / 2.0, a, b)
    return hxp - hxn, hyp - hyn, hzp - hzn


def _campo_bruto(ny, nx, x_center, orient, dist, a, b, L):
    """Hx,Hy (sem escala) no plano da simulacao. orient='normal' -> mag. em x_sim
    (ima a esquerda, empurra em +x); 'tangencial' -> mag. em y_sim (ima abaixo)."""
    xs = np.arange(nx, dtype=np.float64)
    ys = np.arange(ny, dtype=np.float64)
    Xs, Ys = np.meshgrid(xs, ys)          # shape (ny, nx)
    Zout = np.zeros_like(Xs)
    if orient == "normal":
        # magnetizacao em x_sim: formula z_f<-x_sim, x_f<-y_sim, y_f<-z_out(=0)
        Xf = Ys - ny / 2.0
        Yf = Zout
        Zf = Xs + dist                    # dominio a jusante do polo (a esquerda)
        hxf, _, hzf = _barra(Xf, Yf, Zf, a, b, L)
        Hx = hzf                          # componente ao longo da magnetizacao (x)
        Hy = hxf
    elif orient == "tangencial":
        # magnetizacao em y_sim: formula z_f<-y_sim, x_f<-x_sim
        # ima centrado em x=X_CENTER (embaixo da interface) -> campo mais puro em y ali
        Xf = Xs - x_center
        Yf = Zout
        Zf = Ys + dist                    # ima abaixo (em y)
        hxf, _, hzf = _barra(Xf, Yf, Zf, a, b, L)
        Hy = hzf
        Hx = hxf
    else:
        raise ValueError(f"IMA_ORIENT invalido: {orient!r} (use 'normal' ou 'tangencial')")
    return Hx, Hy


def campo_ima(params):
    """Devolve (Hx_fundo, Hy_fundo) arrays (ny,nx), calibrados p/ |H| no centro
    da interface (x=X_CENTER, y=NY/2) valer params['H0'].
    Le de params: NY, NX, X_CENTER, H0, IMA_ORIENT e (opcionais) IMA_DIST/IMA_A/IMA_L."""
    ny, nx = int(params["NY"]), int(params["NX"])
    x_center = float(params.get("X_CENTER", 80.0))
    H0 = float(params["H0"])
    orient = str(params.get("IMA_ORIENT", "normal")).lower()
    # geometria "ima perto" (default): ima COBRE a extensao transversal (alto p/
    # normal, largo p/ tangencial) -> gradiente forte na direcao de crescimento
    # dos dedos, SEM singularidade na borda. Longo fora do plano (b grande -> ~2D).
    # dist default por orientacao: o tangencial precisa de mais folga (ima
    # embaixo, senao a linha y=0 fica colada no polo e o campo estoura)
    dist_default = 60.0 if orient == "normal" else 350.0
    dist = float(params.get("IMA_DIST", dist_default))
    a_default = (ny * 0.6) if orient == "normal" else (nx * 0.6)
    a = float(params.get("IMA_A", a_default))
    L = float(params.get("IMA_L", 120.0))
    b = float(params.get("IMA_B", 5000.0))

    Hx, Hy = _campo_bruto(ny, nx, x_center, orient, dist, a, b, L)

    # calibra a escala p/ |H| = H0 no centro da interface
    yc = ny // 2
    xc = int(round(x_center))
    Hmag_c = np.sqrt(Hx[yc, xc] ** 2 + Hy[yc, xc] ** 2)
    escala = H0 / Hmag_c if Hmag_c > 1e-12 else 0.0
    return (Hx * escala).astype(np.float64), (Hy * escala).astype(np.float64)
