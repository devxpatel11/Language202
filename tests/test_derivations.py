"""Symbolic checks of equations (2), (3), (5), (6), (7), (8) of the paper and of the second derivative used in Appendix B."""
import sympy as sp
a, b, c, FL, d, lam, rho, As, Au, ASu, ALu, ASk, n, r, t, w, K, cS, cL, N, q, h, s, p10, p01 = sp.symbols("a b c F_L delta lambda rho A_s A_u ASu ALu ASk n r t w K c_S c_L N q h s p10 p01", positive=True)
g = a-FL+d
def zero(e): return sp.simplify(sp.expand_log(sp.simplify(e), force=True)) == 0
def test_closed_form():
    G = sp.symbols("G", positive=True); ns = (b/G)**(1/c); assert zero(a-b*ns**(-c)-(a-G))          # F(n*) = a - g = F_L - delta
def test_sensitivity():
    x = (sp.log(b)-sp.log(g))/c/sp.log(2); assert zero(sp.diff(x, FL)-1/(c*g*sp.log(2))); assert zero(sp.diff(x, FL, 2)-1/(c*g**2*sp.log(2)))
def test_variance_of_paired_difference():
    E1 = p10-p01; E2 = p10+p01; assert zero((E2-E1**2)-(p10+p01-(p10-p01)**2))
def test_test_size():
    m = sp.Rational(196, 100)**2*q/(h*s)**2; assert zero(sp.Rational(196, 100)*sp.sqrt(q/m)/s-h); assert round(float(m.subs({q: .3, s: .08, h: 1}))) == 180
def test_mixture(): assert zero((lam*As+(1-lam)*Au)-Au-lam*(As-Au))
def test_volume():
    V = (n*r*t*w/3600+K)/(cL-cS); assert zero((n*r*t*w/3600+K+V*cS)-V*cL)
    V0 = V.subs({K: 0, cS: 0}); assert [sp.simplify(v*sp.diff(V0, v)/V0) for v in (n, r, t, w, cL)] == [1, 1, 1, 1, -1]
def test_cascade(): assert zero(((1-rho)*ASk+rho*ALu)-((1-rho)*ASk+rho*ASu)-rho*(ALu-ASu))
