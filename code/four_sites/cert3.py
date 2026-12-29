"""Numerator of (E3) with S = {a, c}. The notation is that of certdef.py."""


def num(x, w, y, v, z):
    U = x*w + 1
    T = x + w
    Up = y*v + 1
    Tp = y + v
    E1 = x*w*y*v + 1
    E2 = x*y + w*v
    sm = z*(x*w + y*v) + x*v + w*y
    s0 = z*U*Up + T*Tp
    na = z*Up*T + Tp*U

    ac = z*(x*w - 1)*Up + (x - w)*Tp
    ad = z*(x*w - 1)*Up - (x - w)*Tp
    cd = z*U*Up - T*Tp

    a1 = z*E1*T*T
    Da = a1 + E2*U*U
    gp = w*(x + z*y)
    Dc = gp + v*(z*x + y)
    dp = x*(w + z*v)
    Dd = dp + y*(z*w + v)

    q1, q2, q3, q4 = z*x*y + 1, x*y + z, z*x + y, x + z*y
    Lc = w*v*q2*q3*q4 + q1*q3*q4 + w*q1*q2*q4 + v*q1*q2*q3
    DD = Da*Dc*Dd
    return (z*E1*T*s0*s0*DD*Lc
            + w*q1*q2*q4*s0*s0*DD*(U*na)
            + (U*sm*na)*Lc*(s0*Da*dp*Dc + 2*ac*a1*gp*Dd
                            + 2*ad*a1*dp*Dc + 2*cd*gp*dp*Da)
            - 4*z*x*w*(U*na*s0*DD*Lc))
