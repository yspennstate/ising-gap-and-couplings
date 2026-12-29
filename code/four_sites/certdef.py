"""Numerators of the inequalities (E1), (E2) and (E4) to (E7) of the paper.

The arguments are x, w, y, v, z = X_1, X_2, X_3, X_4, X_5, that is, e^{2J} for
the couplings J_ac, J_ad, J_bc, J_bd, J_cd. They may be numbers or polynomials.
The numerator of (E3) is in cert3.py. The denominators are in ident.py.

Notation (E_0 is the mean at J_ab = 0, and theta is the law of the spins at c
and d given that the spin at a is + and the spin at b is -):

  s0             sum of the weights of the states with spin + at c
  sm             sum of the weights of the states with spin + at a and - at b
  ac, ad, ...    s0 times R_ac, R_ad, ...
  a1 : a2        the parts of O_a from equal and from different spins at c, d
  b1 : b2        the same for O_b
  gp : gm        the parts of O_c from spin + and from spin - at d
  dp : dm        the parts of O_d from spin + and from spin - at c
  Da, Db, Dc, Dd the sums a1 + a2, b1 + b2, gp + gm, dp + dm
  na             V_a = 4 x w na / (U T s0)
  Lc             V_c = 4 x y z Lc / (q1 q2 q3 q4 s0)
  Ld             V_d = 4 w v z Ld / (p1 p2 p3 p4 s0)

Further z x w / sm and z y v / sm are the probabilities under theta that both
spins are + and that both are -.
"""


def build(x, w, y, v, z):
    U = x*w + 1
    T = x + w
    Up = y*v + 1
    Tp = y + v
    E1 = x*w*y*v + 1
    E2 = x*y + w*v
    sm = z*(x*w + y*v) + x*v + w*y
    s0 = z*U*Up + T*Tp
    na = z*Up*T + Tp*U

    ab = z*(x*w - 1)*(y*v - 1) + (x - w)*(y - v)
    ac = z*(x*w - 1)*Up + (x - w)*Tp
    ad = z*(x*w - 1)*Up - (x - w)*Tp
    bc = z*U*(y*v - 1) + T*(y - v)
    bd = z*U*(y*v - 1) - T*(y - v)
    cd = z*U*Up - T*Tp

    a1 = z*E1*T*T
    a2 = E2*U*U
    Da = a1 + a2
    b1 = z*E1*Tp*Tp
    b2 = E2*Up*Up
    Db = b1 + b2
    gp = w*(x + z*y)
    gm = v*(z*x + y)
    Dc = gp + gm
    dp = x*(w + z*v)
    dm = y*(z*w + v)
    Dd = dp + dm

    q1, q2, q3, q4 = z*x*y + 1, x*y + z, z*x + y, x + z*y
    Lc = w*v*q2*q3*q4 + q1*q3*q4 + w*q1*q2*q4 + v*q1*q2*q3
    p1, p2, p3, p4 = z*w*v + 1, w*v + z, z*w + v, w + z*v
    Ld = x*y*p2*p3*p4 + p1*p3*p4 + x*p1*p2*p4 + y*p1*p2*p3

    # The entries are functions, so that only the one in use is computed.
    return {
        'E1': lambda: (z*E1*T*s0*s0*Dc*Dd
                       + (ac*gp*Dd + ad*dp*Dc)*(U*sm*na)
                       - 2*z*x*w*U*na*s0*Dc*Dd),
        'E2': lambda: (w*q1*q2*q4*s0*s0*Da*Dd
                       + (ac*a1*Dd + cd*dp*Da)*(sm*Lc)
                       - 2*z*x*w*(Lc*s0*Da*Dd)),
        'E4': lambda: (a2*(s0*sm*Dc*Dd)
                       + (ac*gm*Dd + ad*dm*Dc)*(Da*sm)
                       - (sm - 2*z*y*v)*(Da*s0*Dc*Dd)),
        'E5': lambda: (gm*(s0*Da*Dd*sm)
                       + (ac*a2*Dd + cd*dm*Da)*(Dc*sm)
                       - (z*x*w + x*v - w*y + z*y*v)*(s0*Da*Dc*Dd)),
        'E6': lambda: (s0*(a2*Dc*Dd + gm*Da*Dd + dm*Da*Dc - Da*Dc*Dd)
                       + 2*ac*a2*gm*Dd + 2*ad*a2*dm*Dc + 2*cd*gm*dm*Da),
        'E7': lambda: (x*p1*p2*p4*s0*s0*(Da*Db*Dc*Dd)
                       + (sm*Ld)*(s0*gp*Da*Db*Dd + ab*a1*b2*Dc*Dd
                                  + ac*a1*gp*Db*Dd + ad*a1*dp*Db*Dc
                                  + bc*b2*gp*Da*Dd + bd*b2*dp*Da*Dc
                                  + 2*cd*gp*dp*Da*Db)
                       - 2*z*x*w*(Ld*s0*Da*Db*Dc*Dd)),
    }
