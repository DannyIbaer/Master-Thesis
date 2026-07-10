#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
multineph.py
============
Port a Python de un modelo de hemodinamica renal escrito en Fortran 77
(programa MULTINEPH). Calcula presion y flujo en un tubulo como un problema
de valores de contorno no lineal en dos puntos, acoplado con:

  - el glomerulo (Newton-Raphson, glom/mnewt/mmnewt),
  - la realimentacion tubuloglomerular (feedb + retardo de 3er orden tgfdelay3),
  - la respuesta miogenica de la arteriola aferente multisegmento (myog/vessel/segment),
  - la concentracion tubular de cloruro (chlorid),
  - reabsorcion tubular (reabgrad/reabinf).

Traduccion fiel de los .f originales. Se conserva el indexado 1-based de Fortran
usando arrays de tamano N+1 y columnas 1..2 (la columna/fila 0 se ignora salvo
donde el original use el indice 0, p.ej. q(0:200,2)).

Decisiones tomadas (documentadas en la conversacion):
  * Existen DOS subrutinas REABGRAD (reabgrad.f y reabinf.f). Se usa la version
    reabinf.f (la unica que consume `dreab` del common /progres/, que el programa
    principal varia). Conmutable con USE_REABINF.
  * El fichero ranpres2.dat (presiones aleatorias) no esta presente. Como la linea
    `pa = pa + dpa` esta comentada en el original, esas presiones no afectan al
    resultado; si el fichero falta se usan ceros.

Uso:
    python multineph.py                      # parametros fieles al original (LARGO)
    python multineph.py --stoptime 0.3 --n-outer 1   # ejecucion corta de prueba
"""

import argparse
import math
import os
import sys

import numpy as np

# ---------------------------------------------------------------------------
# Constantes de tamano (equivalentes a los `parameter (np=...)` del Fortran)
# ---------------------------------------------------------------------------
NP = 200            # dimension fisica de los arrays tubulares
NV = 15             # dimension fisica para los sistemas de Newton (np=15)
NS = 100            # dimension fisica para los arrays de segmento

USE_REABINF = True  # True -> reabinf.f (con dreab);  False -> reabgrad.f


def nint(x):
    """Equivalente a NINT de Fortran (redondeo al entero mas cercano,
    .5 se aleja de cero). Aqui todos los argumentos son >= 0."""
    return int(math.floor(x + 0.5)) if x >= 0 else -int(math.floor(-x + 0.5))


# ===========================================================================
#  Estado compartido = bloques COMMON de Fortran
# ===========================================================================
class State:
    """Contiene todos los COMMON blocks. Los nombres siguen al programa
    principal; donde otra rutina renombra posicionalmente las variables del
    mismo bloque, se indica entre parentesis."""

    def __init__(self):
        z = lambda n: np.zeros(n, dtype=np.float64)

        # blank common: pa, pt, ras
        self.pa = 0.0
        self.pt = 0.0
        self.ras = 0.0

        # /tubstruct/ xp, xdl, xal, xd
        self.xp = self.xdl = self.xal = self.xd = 0.0

        # /glomerulus/ kf, ca, ha, res, ks, rv
        self.kf = self.ca = self.ha = self.res = self.ks = self.rv = 0.0

        # /fback/ k, ramax, dras, tpnacl   (en main: k, tgfmax, dtgf, tpnacl)
        self.fb_k = 0.0
        self.ramax = 0.0
        self.dras = 0.0
        self.tpnacl = 0.0

        # /art3/ Td
        self.Td = 0.0

        # /radi/ rad(200), comp(200)
        self.rad = z(NP + 1)
        self.comp = z(NP + 1)

        # /myo/ ap, pg, x1, x2, xmyo1(100), xmyo2(100)
        #       (en myog: pa, pv, x1, x2, xmyo1, xmyo2)
        self.ap = 0.0
        self.pg = 0.0
        self.x1 = 0.0
        self.x2 = 0.0
        self.xmyo1 = z(NS + 1)
        self.xmyo2 = z(NS + 1)

        # /seg1/ hn, rn, rhoe, rhomn, neta, km, ke, rm, r0, po
        self.hn = z(NS + 1)
        self.rn = z(NS + 1)
        self.rhoe = z(NS + 1)
        self.rhomn = z(NS + 1)
        self.neta = 0.0
        self.km = z(NS + 1)
        self.ke = z(NS + 1)
        self.rm = z(NS + 1)
        self.r0 = z(NS + 1)
        self.po = 0.0

        # /seg2/ kr(100)
        self.kr = z(NS + 1)

        # /seg3/ Tn, gm, taum, tauz
        self.Tn = z(NS + 1)
        self.gm = z(NS + 1)
        self.taum = z(NS + 1)
        self.tauz = z(NS + 1)

        # /vesdat/ res0, vesrad1, vesrad2, wallh, tension1, tension2
        self.res0 = 0.0
        self.vesrad1 = z(NS + 1)
        self.vesrad2 = z(NS + 1)
        self.wallh = z(NS + 1)
        self.tension1 = z(NS + 1)
        self.tension2 = z(NS + 1)

        # /progres/ time, dreab
        self.time = 0.0
        self.dreab = 0.0

        # /konstants/ nsegments
        self.nsegments = 0

        # /chl/ cint(200)   (inicializado a 0.15 via DATA en chlorid)
        self.cint = np.full(NP + 1, 0.15, dtype=np.float64)

        # /rasp/ comp (escalar usado en glom; distinto del array /radi/ comp)
        self.comp_rasp = 0.0

        # /xyz/ g, h   (bitri <-> bound2)
        self.g = 0.0
        self.h = 0.0

        # /dtime/ dt   (vessel escribe xdt; segment lee dt)
        self.dt_seg = 0.0

        # /input/ p, xt, s   (vessel <-> segment)
        self.in_p = 0.0
        self.in_xt = 0.0
        self.in_s = 0


# ===========================================================================
#  Algebra lineal: LUDCMP / LUBKSB (Numerical Recipes)
# ===========================================================================
def ludcmp(a, n):
    """Descomposicion LU in-place de a[1..n,1..n]. Devuelve (indx, d)."""
    TINY = 1.0e-20
    indx = np.zeros(n + 1, dtype=np.int64)
    vv = np.zeros(n + 1, dtype=np.float64)
    d = 1.0
    for i in range(1, n + 1):
        aamax = 0.0
        for j in range(1, n + 1):
            if abs(a[i, j]) > aamax:
                aamax = abs(a[i, j])
        if aamax == 0.0:
            print(" ".join(repr(a[i, j]) for j in range(1, n + 1)))
            print(i, n)
            print("PAUSE: Singular matrix")
        vv[i] = 1.0 / aamax
    imax = 1
    for j in range(1, n + 1):
        if j > 1:
            for i in range(1, j):
                s = a[i, j]
                if i > 1:
                    for k in range(1, i):
                        s -= a[i, k] * a[k, j]
                    a[i, j] = s
        aamax = 0.0
        for i in range(j, n + 1):
            s = a[i, j]
            if j > 1:
                for k in range(1, j):
                    s -= a[i, k] * a[k, j]
                a[i, j] = s
            dum = vv[i] * abs(s)
            if dum >= aamax:
                imax = i
                aamax = dum
        if j != imax:
            for k in range(1, n + 1):
                dum = a[imax, k]
                a[imax, k] = a[j, k]
                a[j, k] = dum
            d = -d
            vv[imax] = vv[j]
        indx[j] = imax
        if j != n:
            if a[j, j] == 0.0:
                a[j, j] = TINY
            dum = 1.0 / a[j, j]
            for i in range(j + 1, n + 1):
                a[i, j] *= dum
    if a[n, n] == 0.0:
        a[n, n] = TINY
    return indx, d


def lubksb(a, n, indx, b):
    """Resuelve A x = b in-place sobre b[1..n] usando la LU de ludcmp."""
    ii = 0
    for i in range(1, n + 1):
        ll = indx[i]
        s = b[ll]
        b[ll] = b[i]
        if ii != 0:
            for j in range(ii, i):
                s -= a[i, j] * b[j]
        elif s != 0.0:
            ii = i
        b[i] = s
    for i in range(n, 0, -1):
        s = b[i]
        if i < n:
            for j in range(i + 1, n + 1):
                s -= a[i, j] * b[j]
        b[i] = s / a[i, i]


# ===========================================================================
#  Newton-Raphson multidimensional: MNEWT / MMNEWT
# ===========================================================================
def mnewt(usrfun, ntrial, x, n, tolx, tolf, st):
    """Itera Newton-Raphson sobre x[1..n]. usrfun(x, alpha, beta, st)
    rellena alpha (jacobiano) y beta (-F)."""
    npd = NV
    alpha = np.zeros((npd + 1, npd + 1), dtype=np.float64)
    beta = np.zeros(npd + 1, dtype=np.float64)
    for _ in range(ntrial):
        usrfun(x, alpha, beta, st)
        errf = sum(abs(beta[i]) for i in range(1, n + 1))
        if errf <= tolf:
            return
        indx, d = ludcmp(alpha, n)
        lubksb(alpha, n, indx, beta)
        errx = 0.0
        for i in range(1, n + 1):
            errx += abs(beta[i])
            x[i] += beta[i]
        if errx <= tolx:
            return
    print("PAUSE: MNEWT exceeding max number of iterations")


def mmnewt(usrfun, ntrial, x, n, tolx, tolf, st):
    """Variante de mnewt para las ecuaciones glomerulares: tras cada paso
    fuerza que p = (pg - pt) - 0.1631*ce - 0.00294*ce^2 > 0 reduciendo el paso."""
    npd = NV
    alpha = np.zeros((npd + 1, npd + 1), dtype=np.float64)
    beta = np.zeros(npd + 1, dtype=np.float64)
    bcoef = -0.1631
    ccoef = -0.00294
    for _ in range(ntrial):
        usrfun(x, alpha, beta, st)
        errf = sum(abs(beta[i]) for i in range(1, n + 1))
        if errf <= tolf:
            return
        indx, d = ludcmp(alpha, n)
        lubksb(alpha, n, indx, beta)
        errx = 0.0
        for i in range(1, n + 1):
            errx += abs(beta[i])
            x[i] += beta[i]
        if errx <= tolx:
            return
        a = x[3] - st.pt
        p = a + bcoef * x[6] + ccoef * x[6] * x[6]
        while p <= 0.0:
            for i in range(1, n + 1):
                beta[i] = 0.5 * beta[i]
                x[i] -= beta[i]
            a = x[3] - st.pt
            p = a + bcoef * x[6] + ccoef * x[6] * x[6]
    print("PAUSE: MMNEWT exceeding max number of iterations")


# ===========================================================================
#  Funciones "stamfunktion" (antiderivadas) stm1..stm5  y  f, dfdpg
# ===========================================================================
def stm1(x, a, b, c):
    q = 4.0 * a * c - b * b
    return (-1.0 / math.sqrt(-q)) * math.log(
        (2.0 * c * x + b + math.sqrt(-q)) / (math.sqrt(-q) - 2.0 * c * x - b)
    )


def stm2(x, a, b, c):
    return (1.0 / (2.0 * a)) * math.log(x * x / (a + b * x + c * x * x)) \
        - (b / (2.0 * a)) * stm1(x, a, b, c)


def stm3(x, a, b, c):
    q = 4.0 * a * c - b * b
    return (2.0 * c * x + b) / (q * (a + b * x + c * x * x)) \
        + (2.0 * c / q) * stm1(x, a, b, c)


def stm4(x, a, b, c):
    return 1.0 / (2.0 * a * (a + b * x + c * x * x)) \
        - (b / (2.0 * a)) * stm3(x, a, b, c) + stm2(x, a, b, c) / a


def stm5(x, a, b, c):
    return -1.0 / (a * x * (a + b * x + c * x * x)) \
        - (2.0 * b / a) * stm4(x, a, b, c) - (3.0 * c / a) * stm3(x, a, b, c)


def f_func(ca, ce, pg, pt, kf, gpf):
    a = pg - pt
    b = -0.1631
    c = -0.00294
    integ1 = (b / (2.0 * a * a)) * math.log((a + b * ce + c * ce * ce) / (ce * ce)) \
        - 1.0 / (a * ce) + (b * b / (2.0 * a * a) - c / a) * stm1(ce, a, b, c)
    integ2 = (b / (2.0 * a * a)) * math.log((a + b * ca + c * ca * ca) / (ca * ca)) \
        - 1.0 / (a * ca) + (b * b / (2.0 * a * a) - c / a) * stm1(ca, a, b, c)
    return integ1 - integ2 - kf / (gpf * ca)


def dfdpg(ca, ce, pt, pg):
    a = pg - pt
    b = -0.1631
    c = -0.00294
    return -(stm5(ce, a, b, c) - stm5(ca, a, b, c))


def feedb(nacl1, nacl2, st):
    nacl = (nacl1 + nacl2) / 2.0
    return st.ramax - st.dras / (1.0 + math.exp(st.fb_k * (nacl - st.tpnacl)))


# ===========================================================================
#  glom: ecuaciones algebraicas del glomerulo (usrfun para mnewt/mmnewt)
# ===========================================================================
def glom(x, alfa, beta, st):
    for i in range(1, 16):
        beta[i] = 0.0
        for j in range(1, 16):
            alfa[i, j] = 0.0

    sngfr = x[1]
    gpf = x[2]
    pg = x[3]
    re = x[4]
    he = x[5]
    ce = x[6]

    a = 0.1631
    b = 0.00294
    pg0 = 55.00
    comp = 0.0
    st.comp_rasp = comp
    acomp = 2.0 / 3.0 * comp

    pa, pt, ras = st.pa, st.pt, st.ras
    kf, ca, ha, res, ks, rv = st.kf, st.ca, st.ha, st.res, st.ks, st.rv

    beta[1] = sngfr - (1.0 - ca / ce) * gpf
    beta[2] = gpf - (1.0 - ha) * (pa - pg) / (ras * math.exp(ks * ha))
    beta[3] = pg - re * (gpf / (1 - ha) - sngfr) - gpf * rv / (1 - ha)
    beta[4] = re - (res + acomp * (pg - pg0)) * math.exp(ks * he)
    beta[5] = he - 1.0 / (1 + (ca / ce) * ((1 - ha) / ha))
    beta[6] = f_func(ca, ce, pg, pt, kf, gpf)

    alfa[1, 1] = -1.0
    alfa[1, 2] = 1.0 - ca / ce
    alfa[1, 6] = gpf * (ca / (ce * ce))
    alfa[2, 2] = -1.0
    alfa[2, 3] = -(1.0 - ha) / (ras * math.exp(ks * ha))
    alfa[3, 1] = -re
    alfa[3, 2] = (re + rv) / (1 - ha)
    alfa[3, 3] = -1.0
    alfa[3, 4] = gpf / (1.0 - ha) - sngfr
    alfa[4, 3] = acomp * math.exp(ks * he)
    alfa[4, 4] = -1.0
    alfa[4, 5] = (res + acomp * (pg - pg0)) * ks * math.exp(ks * he)
    alfa[5, 5] = -1.0
    alfa[5, 6] = (ca * ((1.0 - ha) / ha) / (ce + ca * ((1.0 - ha) / ha)) ** 2)
    alfa[6, 2] = -kf / (ca * gpf * gpf)
    alfa[6, 3] = -dfdpg(ca, ce, pt, pg)
    alfa[6, 6] = -1.0 / (ce * ce * (pg - pt - a * ce - b * ce * ce))


# ===========================================================================
#  bound2: segunda condicion de contorno (usrfun para mnewt dentro de bitri)
# ===========================================================================
def bound2(x, alpha, beta, st):
    slope = 2.33e-8
    inter = 1.738e-3
    g, h = st.g, st.h
    beta[1] = -(x[1] - h - g * x[2])
    beta[2] = -(-x[1] + x[2] * (slope * x[2] + inter) ** 4)
    alpha[1, 1] = 1.0
    alpha[1, 2] = -g
    alpha[2, 1] = -1.0
    alpha[2, 2] = (slope * x[2] + inter) ** 4 \
        + 4 * slope * x[2] * (slope * x[2] + inter) ** 3


# ===========================================================================
#  segment / sigm: pared del vaso (usrfun para mnewt dentro de vessel)
# ===========================================================================
def sigm(z):
    return 3.0 * math.exp(z) / (math.exp(z) + 2.0 * math.exp(-0.5 * z))


def dsigm(z):
    return 0.5 * (3.0 * math.exp(z) / (math.exp(z) + 2.0 * math.exp(-0.5 * z))
                  - 3.0 * math.exp(z) * (math.exp(z) - math.exp(-0.5 * z))
                  / (math.exp(z) + 2.0 * math.exp(-0.5 * z)) ** 2)


def segment(x, alpha, beta, st):
    s = st.in_s
    p = st.in_p
    xt = st.in_xt
    dt = st.dt_seg
    po = st.po
    rold = st.vesrad1   # posicion 2 de /vesdat/

    r = x[1]
    h = x[2]
    T = x[3]

    for j in range(1, 4):
        beta[j] = 0.0
        for i in range(1, 4):
            alpha[i, j] = 0.0

    rn_s = st.rn[s]
    hn_s = st.hn[s]
    rhoe_s = st.rhoe[s]
    rhomn_s = st.rhomn[s]
    km_s = st.km[s]
    ke_s = st.ke[s]
    rm_s = st.rm[s]
    r0_s = st.r0[s]
    neta = st.neta
    sxt = sigm(xt)

    beta[1] = -(p * r - po * (r + h) - T)
    beta[2] = -(-r + math.sqrt(r * r + 2 * rn_s * hn_s + hn_s * hn_s) - h)
    beta[3] = -(rhoe_s * h * (math.exp(ke_s * (r - r0_s)) - 1) * (dt * rn_s)
                + rhomn_s * sxt * h * math.exp((-km_s) * (r - rm_s) ** 2) * (dt * rn_s)
                + neta * (r - rold[s]) * h - T * (dt * rn_s))

    alpha[1, 1] = p - po
    alpha[1, 2] = -po
    alpha[1, 3] = -1.0

    alpha[2, 1] = -1.0 + r / math.sqrt(r * r + 2.0 * rn_s * hn_s + hn_s * hn_s)
    alpha[2, 2] = -1.0

    alpha[3, 1] = rhoe_s * h * math.exp(ke_s * (r - r0_s)) * ke_s * (dt * rn_s) \
        + 2.0 * rhomn_s * sxt * h * math.exp((-km_s) * (r - rm_s) ** 2) \
        * (-km_s * (r - rm_s)) * (dt * rn_s) + neta * h
    alpha[3, 2] = rhoe_s * (math.exp(ke_s * (r - r0_s)) - 1) * (dt * rn_s) \
        + rhomn_s * sxt * math.exp((-km_s) * (r - rm_s) ** 2) * (dt * rn_s) \
        + neta * (r - rold[s])
    alpha[3, 3] = -(dt * rn_s)


# ===========================================================================
#  vessel: resuelve radio/tension/pared de cada segmento
# ===========================================================================
def vessel(pa, pv, xtot, dt, nsegments, st):
    st.dt_seg = dt
    tolx = 1.0e-6
    tolf = 1.0e-6
    ntrial = 30
    n = 3

    segres = np.zeros(NS + 1, dtype=np.float64)
    segres[0] = st.res0

    vesrad = st.vesrad2     # posicion 3 de /vesdat/
    wallh = st.wallh
    tension2 = st.tension2

    euknorm = 1.0
    while euknorm > 1.0e-6:
        euknorm = 0.0
        for j in range(1, nsegments + 1):
            segres[j] = segres[j - 1] + st.kr[j] / vesrad[j] ** 4
        for j in range(1, nsegments + 1):
            st.in_p = pa - (pa - pv) * (segres[j - 1] + segres[j]) \
                / (2.0 * segres[nsegments])
            st.in_xt = xtot[j]
            xdata = np.zeros(NV + 1, dtype=np.float64)
            xdata[1] = vesrad[j]
            xdata[2] = wallh[j]
            xdata[3] = tension2[j]
            st.in_s = j
            mnewt(segment, ntrial, xdata, n, tolx, tolf, st)
            normrad = abs((vesrad[j] - xdata[1]) / vesrad[j])
            normh = abs((wallh[j] - xdata[2]) / wallh[j])
            normt = abs((tension2[j] - xdata[3]) / tension2[j])
            euknorm += normrad + normh + normt
            vesrad[j] = xdata[1]
            wallh[j] = xdata[2]
            tension2[j] = xdata[3]


# ===========================================================================
#  xtgf: activacion TGF en el segmento n
# ===========================================================================
def xtgf(x, n):
    if n == 1:
        return 0.25 * x
    if n == 2:
        return 1.0 * x
    return 0.0


# ===========================================================================
#  myog: calcula la resistencia aferente ras2
# ===========================================================================
def myog(nsegments, dt, st):
    pa = st.ap      # posicion 1 de /myo/
    pv = st.pg      # posicion 2 de /myo/
    x2 = st.x2

    oldtens = st.tension1   # posicion 5 de /vesdat/
    tension = st.tension2   # posicion 6
    vesrad2 = st.vesrad2

    xtot = np.zeros(NS + 1, dtype=np.float64)
    inttens = np.zeros(NS + 1, dtype=np.float64)

    for j in range(1, nsegments + 1):
        xtot[j] = st.xmyo2[j] + xtgf(x2, j)

    vessel(pa, pv, xtot, dt, nsegments, st)

    norm = 1.0
    tensnorm = 1.0
    while norm > 1.0e-6 or tensnorm > 1.0e-6:
        norm = 0.0
        tensnorm = 0.0
        for j in range(1, nsegments + 1):
            new = (st.xmyo1[j] - (dt / st.taum[j]) * (st.xmyo1[j] / 2.0
                   - st.gm[j] * ((oldtens[j] + tension[j]) / 2.0 - st.Tn[j]
                   + st.tauz[j] * (tension[j] - oldtens[j]) / dt))) \
                / (1.0 + dt / (2.0 * st.taum[j]))
            norm += abs(st.xmyo2[j] - new)
            st.xmyo2[j] = new

        for j in range(1, nsegments + 1):
            inttens[j] = tension[j]

        for j in range(1, nsegments + 1):
            xtot[j] = st.xmyo2[j] + xtgf(x2, j)

        vessel(pa, pv, xtot, dt, nsegments, st)

        for j in range(1, nsegments + 1):
            tensnorm += abs((tension[j] - inttens[j]) / tension[j])

    segres = np.zeros(NS + 1, dtype=np.float64)
    segres[0] = st.res0
    for i in range(1, nsegments + 1):
        segres[i] = segres[i - 1] + st.kr[i] / vesrad2[i] ** 4
    return segres[nsegments]      # ras2


# ===========================================================================
#  tgfdelay3: retardo de 3er orden de la respuesta aferente
# ===========================================================================
def tgfdelay3(nacl, dt, imd, st):
    """Devuelve los nuevos (z2, y2, x2). El programa principal los asigna a
    z2, y2, x2 (y x2 va al common /myo/ que lee myog)."""
    n = 3
    a = np.zeros((NV + 1, NV + 1), dtype=np.float64)
    b = np.zeros(NV + 1, dtype=np.float64)
    yold = np.zeros(NV + 1, dtype=np.float64)

    Td = st.Td
    yold[0] = 2.0 * feedb(nacl[imd, 1], nacl[imd, 2], st)
    yold[1] = st.z1
    yold[2] = st.y1
    yold[3] = st.x1

    for i in range(1, n + 1):
        b[i] = (n / Td) * (yold[i - 1] / 2.0 - yold[i] / 2.0) + yold[i] / dt
    for i in range(1, n + 1):
        a[i, i] = (n / (2.0 * Td) + 1.0 / dt)
    for i in range(2, n + 1):
        a[i, i - 1] = -n / (2.0 * Td)

    indx, d = ludcmp(a, n)
    lubksb(a, n, indx, b)

    z2 = b[1]
    y2 = b[2]
    x2 = b[3]
    return z2, y2, x2


# ===========================================================================
#  radius: radio y compliance tubular
# ===========================================================================
def radius(p, dz, r, st):
    pcomp = 9.9758e-9
    pxint = 9.9825e-4
    pint = 5 * 1.33322368e3
    xp = st.xp
    rad = st.rad
    comp = st.comp
    for i in range(1, r + 1):
        pavg = (p[i, 1] + p[i, 2] + p[i + 1, 1] + p[i + 1, 2]) / 4.0
        x = (i - 0.5) * dz
        if x <= xp:
            rad[i] = pcomp * (pavg - pint) + pxint
            comp[i] = pcomp
        else:
            rad[i] = 1.0e-8 * pavg + 7.9e-4
            comp[i] = 1.0e-8


# ===========================================================================
#  reabgrad / reabinf: tasa de reabsorcion tubular (REABGRAD)
# ===========================================================================
def reabgrad(reab, nacl, r, dz, st):
    """Version reabgrad.f (sin infusion ni dependencia temporal)."""
    k1, k2, lreab, ph2o = 5.6e-7, 1.3, 37.33e-8, 2.0e-5
    xp, xdl = st.xp, st.xdl
    cint = st.cint
    for i in range(1, r + 1):
        if (i - 0.5) * dz <= xp:
            reab[i] = k1 * math.exp(-k2 * (i - 0.5) * dz)
        elif (i - 0.5) * dz <= xdl:
            reab[i] = ph2o * 2.0 * (cint[i] + (0.15 / (2.0 * ((xdl - xp) / dz)))
                                    - (nacl[i, 1] + nacl[i, 2]) / 2.0)
        else:
            reab[i] = 0.0


def reabinf(reab, nacl, r, dz, st):
    """Version reabinf.f (con modulacion temporal de la reabsorcion proximal
    via dreab, e infusion -aqui anulada por el factor 0.0 del original)."""
    k1, k2, lreab, ph2o = 5.6e-7, 1.3, 37.33e-8, 2.0e-5
    tstart, infus = 0.0, 8.33e-8
    xp, xdl = st.xp, st.xdl
    cint = st.cint
    time = st.time
    dreab = st.dreab
    for i in range(1, r + 1):
        if (i - 0.5) * dz <= xp:
            k_mod = k1 * (1 + (1 - math.exp(-0.01 * (time - tstart))) * dreab)
            reab[i] = k_mod * math.exp(-k2 * (i - 0.5) * dz)
        elif (i - 0.5) * dz <= xdl:
            reab[i] = ph2o * 2.0 * (cint[i] + (0.15 / (2.0 * ((xdl - xp) / dz)))
                                    - (nacl[i, 1] + nacl[i, 2]) / 2.0)
        else:
            reab[i] = 0.0
    if time >= tstart:
        dinf = 0.0 * infus * (1 - math.exp(-0.1 * (time - tstart)))
        reab[23] += dinf
        reab[25] += dinf
        reab[24] += 2.0 * dinf


REABGRAD = reabinf if USE_REABINF else reabgrad


# ===========================================================================
#  pde: coeficientes del esquema de diferencias finitas
# ===========================================================================
def pde(a, b, c, d, p, q, reab, dt, dz, r, st):
    pi = 3.141592653589
    eta = 7.2e-3
    rho = 1.0
    rad = st.rad
    comp = st.comp
    for i in range(1, r + 1):
        b[i, 1] = 1.0 / dt + 4.0 * eta / (rho * rad[i] * rad[i])
        b[i, 2] = -pi * rad[i] * rad[i] / (rho * dz)
        b[i, 3] = 1.0 / (2.0 * pi * rad[i] * comp[i] * dz)
        b[i, 4] = 1.0 / dt

        a[i, 1] = b[i, 1]
        a[i, 3] = -b[i, 3]
        c[i, 2] = -b[i, 2]
        c[i, 4] = b[i, 4]

        d[i, 1] = b[i, 2] * (p[i + 1, 1] - p[i, 1]) \
            + (2.0 * b[i, 4] - b[i, 1]) * (q[i, 1] + q[i - 1, 1])
        d[i, 2] = -b[i, 3] * (q[i, 1] - q[i - 1, 1]) \
            + b[i, 4] * (p[i + 1, 1] + p[i, 1]) - reab[i] / (pi * rad[i] * comp[i])

    d[1, 1] = d[1, 1] - b[1, 1] * q[0, 2]
    d[1, 2] = d[1, 2] + b[1, 3] * q[0, 2]


# ===========================================================================
#  bitri: resuelve el sistema bi-tridiagonal (algoritmo de von Rosenberg)
# ===========================================================================
def bitri(a, b, c, d, u, v, r, st):
    lam = np.zeros((NP + 1, 5), dtype=np.float64)
    gam = np.zeros((NP + 1, 3), dtype=np.float64)
    bet = np.zeros(5, dtype=np.float64)
    delt = np.zeros(3, dtype=np.float64)
    x = np.zeros(NV + 1, dtype=np.float64)

    bet[1] = b[1, 1]
    bet[2] = b[1, 2]
    bet[3] = b[1, 3]
    bet[4] = b[1, 4]
    my = bet[1] * bet[4] - bet[2] * bet[3]
    delt[1] = d[1, 1]
    delt[2] = d[1, 2]

    for i in range(1, r + 1):
        gam[i, 1] = (bet[4] * delt[1] - bet[2] * delt[2]) / my
        gam[i, 2] = (bet[1] * delt[2] - bet[3] * delt[1]) / my

        if i == r:
            continue  # goto 10

        lam[i, 2] = (bet[4] * c[i, 2] - bet[2] * c[i, 4]) / my
        lam[i, 4] = (bet[1] * c[i, 4] - bet[3] * c[i, 2]) / my

        bet[1] = b[i + 1, 1]
        bet[2] = b[i + 1, 2] - a[i + 1, 1] * lam[i, 2]
        bet[3] = b[i + 1, 3]
        bet[4] = b[i + 1, 4] - a[i + 1, 3] * lam[i, 2]
        my = bet[1] * bet[4] - bet[2] * bet[3]

        if i == r - 1:
            st.g = (bet[4] * b[r, 2] - bet[2] * (-b[r, 4])) / my
            st.h = (bet[4] * (d[r, 1] - a[r, 1] * gam[r - 1, 1])
                    - bet[2] * (d[r, 2] - a[r, 3] * gam[r - 1, 1])) / my

            ntrial = 40
            tolx = 1e-12
            tolf = 1e-12
            n = 2
            x[1] = u[r]
            x[2] = v[r + 1]
            mnewt(bound2, ntrial, x, n, tolx, tolf, st)
            v[r + 1] = x[2]
            d[i + 1, 1] = d[r, 1] + b[r, 2] * v[r + 1]
            d[i + 1, 2] = d[r, 2] - b[r, 4] * v[r + 1]

        delt[1] = d[i + 1, 1] - a[i + 1, 1] * gam[i, 1]
        delt[2] = d[i + 1, 2] - a[i + 1, 3] * gam[i, 1]

    u[r] = gam[r, 1]
    v[r] = gam[r, 2]
    for i in range(r - 1, 0, -1):
        u[i] = gam[i, 1] - lam[i, 2] * v[i + 1]
        v[i] = gam[i, 2] - lam[i, 4] * v[i + 1]


# ===========================================================================
#  chlorid: concentracion tubular de cloruro
# ===========================================================================
def chlorid(p, q, u, reab, dz, dt, r, st):
    pi = 3.141592653589
    Pna = np.full(NP + 1, 3.4e-7, dtype=np.float64)
    Km = 0.02
    Vm = np.full(NP + 1, 1.0e-7, dtype=np.float64)
    cint = st.cint
    rad = st.rad
    xp, xdl, xal = st.xp, st.xdl, st.xal

    b1 = np.zeros(NP + 1, dtype=np.float64)
    b2 = np.zeros(NP + 1, dtype=np.float64)
    b3 = np.zeros(NP + 1, dtype=np.float64)
    b4 = np.zeros(NP + 1, dtype=np.float64)
    b5 = np.zeros(NP + 1, dtype=np.float64)

    ioffset = nint((xal - xp) / dz) - 1
    for i in range(nint(xp / dz) + 1, nint(xdl / dz) + 1):
        cint[i] = 0.150 + (i - nint(xp / dz) - 0.5) * 0.150 / ((xdl - xp) / dz)
        cint[i + ioffset] = cint[i]
        ioffset -= 2
        Vm[i] = 0.0

    for i in range(nint((xal + 0.2) / dz) + 1, r + 1):
        Vm[i] = 6.52e-8

    for i in range(nint(xp / dz) + 1, r + 1):
        a1 = (q[i, 1] + q[i - 1, 1] + q[i, 2] + q[i - 1, 2]) / (8.0 * dz)
        a2 = pi * rad[i] * rad[i] / (2.0 * dt)
        a3 = reab[i] / 4.0
        a4 = Pna[i] / 4.0
        b1[i] = a1 - a2 + a3 - a4
        b2[i] = a1 - a2 - a3 + a4
        b3[i] = a1 + a2 + a3 - a4
        b4[i] = a1 + a2 - a3 + a4
        b5[i] = Pna[i] * cint[i]

    for i in range(nint(xp / dz) + 1, r + 1):
        a5 = b5[i] - Vm[i] * (1.0 / (1.0 + Km
              / ((u[i - 1, 1] + u[i, 1] + u[i - 1, 2] + u[i, 2]) / 4.0)))
        u[i, 2] = (b1[i] * u[i - 1, 2] - b2[i] * u[i, 1]
                   + b3[i] * u[i - 1, 1] + a5) / b4[i]


# ===========================================================================
#  nephron: un paso de tiempo del sistema tubular+glomerular+cloruro
# ===========================================================================
def nephron(vglom, p, q, nacl, dt, dz, r, st):
    maxstep = 30
    conv1 = 7.50061682704e-4
    conv2 = 1.66666666667e-8
    n = 6
    ntrial = 30
    tolx = 5.0e-7
    tolf = 5.0e-7

    a = np.zeros((NP + 1, 5), dtype=np.float64)
    b = np.zeros((NP + 1, 5), dtype=np.float64)
    c = np.zeros((NP + 1, 5), dtype=np.float64)
    d = np.zeros((NP + 1, 3), dtype=np.float64)
    u = np.zeros(NP + 1, dtype=np.float64)
    v = np.zeros(NP + 1, dtype=np.float64)
    reab = np.zeros(NP + 1, dtype=np.float64)
    xnacl = np.zeros(NP + 1, dtype=np.float64)

    u[r] = q[r, 1]
    v[r + 1] = p[r + 1, 1]

    radius(p, dz, r, st)

    itstep = 0
    euknorm = 1.0
    sum3 = 1.0

    while (euknorm > 1e-3 or sum3 > 1.0e-5) and itstep <= maxstep:
        st.pt = p[1, 2] * conv1
        mmnewt_or_mnewt = mnewt
        mnewt(glom, ntrial, vglom, n, tolx, tolf, st)
        q[0, 2] = vglom[1] * conv2

        REABGRAD(reab, nacl, r, dz, st)
        pde(a, b, c, d, p, q, reab, dt, dz, r, st)
        bitri(a, b, c, d, u, v, r, st)

        st.pt = v[1] * conv1
        mmnewt(glom, ntrial, vglom, n, tolx, tolf, st)
        u[0] = vglom[1] * conv2

        sum1 = 0.0
        sum2 = 0.0
        for i in range(1, r + 2):
            sum1 += abs((q[i - 1, 2] - u[i - 1]) / q[i - 1, 2])
            sum2 += abs((p[i, 2] - v[i]) / p[i, 2])
        euknorm = sum1 + sum2

        for i in range(1, r + 2):
            q[i - 1, 2] = u[i - 1]
            p[i, 2] = v[i]

        radius(p, dz, r, st)

        lo = nint(1.0 / dz)
        for i in range(lo, r + 1):
            xnacl[i] = nacl[i, 2]

        chlorid(p, q, nacl, reab, dz, dt, r, st)

        sum3 = 0.0
        for i in range(lo, r + 1):
            sum3 += abs((nacl[i, 2] - xnacl[i]) / xnacl[i])

        itstep += 1

    if itstep > maxstep:
        print("PAUSE: itstep exceeds maxstep")


# ===========================================================================
#  init: condiciones iniciales miogenicas (init5.f)
# ===========================================================================
def init(pa, pv, xgm, xtaum, st):
    st.nsegments = 2
    nsegments = st.nsegments

    st.neta = 10.0e5
    rhoe_k = 25.56
    wall_lum_rat = 5.0
    st.res0 = 0.015
    res12 = (0.045 - st.res0)
    st.po = 0.0

    rmax = 20.0e-4
    rmin = 10.0e-4
    rref = 20.0e-4
    dr = (rmax - rmin) / (nsegments - 1)

    kemin = 8652.0
    kmmin = 2.187e6

    gmax = 0.08
    gmin = 0.04
    dg = (gmax - gmin) / (nsegments - 1)

    tauzmax = 0.0
    tauzmin = 0.0
    dtauz = (tauzmax - tauzmin) / (nsegments - 1)

    segres = np.zeros(NS + 1, dtype=np.float64)
    pseg = np.zeros(NS + 1, dtype=np.float64)

    for i in range(1, nsegments + 1):
        st.rn[i] = rmax - dr * (i - 1)
        segres[i] = res12 / nsegments
        st.kr[i] = segres[i] * st.rn[i] ** 4
        pseg[i] = pa - (pa - pv) * ((st.res0 + res12 * (i - 0.5) / float(nsegments))
                                    / (st.res0 + res12))
        st.hn[i] = st.rn[i] / wall_lum_rat
        st.Tn[i] = pseg[i] * st.rn[i] - st.po * (st.rn[i] + st.hn[i])
        st.rm[i] = 1.25 * st.rn[i]
        st.r0[i] = 0.7 * st.rn[i]
        st.ke[i] = kemin * ((0.7 * rref - rref) / (st.r0[i] - st.rn[i]))
        st.km[i] = kmmin * (((1.25 * rref - rref) / (st.rm[i] - st.rn[i]))) ** 2
        st.rhoe[i] = rhoe_k
        st.rhomn[i] = (st.Tn[i] - st.rhoe[i] * st.hn[i]
                       * (math.exp(st.ke[i] * (st.rn[i] - st.r0[i])) - 1.0)) \
            / (st.hn[i] * math.exp(-st.km[i] * (st.rn[i] - st.rm[i]) ** 2))
        st.taum[i] = xtaum
        st.tauz[i] = tauzmax - dtauz * (i - 1)
        st.gm[1] = xgm
        st.gm[2] = 0.01

        st.vesrad1[i] = st.rn[i]
        st.vesrad2[i] = st.rn[i]
        st.wallh[i] = st.hn[i]
        st.tension1[i] = st.Tn[i]
        st.tension2[i] = st.Tn[i]
        st.xmyo1[i] = 0.0
        st.xmyo2[i] = st.xmyo1[i]


# ===========================================================================
#  ran1 / randinit (Numerical Recipes). Resultados no usados por la salida,
#  pero se incluyen por fidelidad.
# ===========================================================================
class Ran1:
    M1, IA1, IC1 = 259200, 7141, 54773
    M2, IA2, IC2 = 134456, 8121, 28411
    M3, IA3, IC3 = 243000, 4561, 51349

    def __init__(self):
        self.iff = 0
        self.R = [0.0] * 98
        self.ix1 = self.ix2 = self.ix3 = 0

    def __call__(self, idum):
        RM1 = 1.0 / self.M1
        RM2 = 1.0 / self.M2
        if idum < 0 or self.iff == 0:
            self.iff = 1
            self.ix1 = (self.IC1 - idum) % self.M1
            self.ix1 = (self.IA1 * self.ix1 + self.IC1) % self.M1
            self.ix2 = self.ix1 % self.M2
            self.ix1 = (self.IA1 * self.ix1 + self.IC1) % self.M1
            self.ix3 = self.ix1 % self.M3
            for j in range(1, 98):
                self.ix1 = (self.IA1 * self.ix1 + self.IC1) % self.M1
                self.ix2 = (self.IA2 * self.ix2 + self.IC2) % self.M2
                self.R[j] = (float(self.ix1) + float(self.ix2) * RM2) * RM1
        self.ix1 = (self.IA1 * self.ix1 + self.IC1) % self.M1
        self.ix2 = (self.IA2 * self.ix2 + self.IC2) % self.M2
        self.ix3 = (self.IA3 * self.ix3 + self.IC3) % self.M3
        j = 1 + (97 * self.ix3) // self.M3
        val = self.R[j]
        self.R[j] = (float(self.ix1) + float(self.ix2) * RM2) * RM1
        return val, idum


def randinit(idum):
    ran1 = Ran1()
    t = np.zeros(25); k = np.zeros(25); w = np.zeros(25); y = np.zeros(25)
    for i in range(1, 25):
        v, idum = ran1(idum); t[i] = v * (18.0 - 1.0) + 1.0
        v, idum = ran1(idum); k[i] = v * (100.0 - 70.0) + 70.0
        v, idum = ran1(idum); w[i] = v * (0.09 - 0.03) + 0.03
        v, idum = ran1(idum); y[i] = v * (12.0 - 4.0) + 4.0
    return t, k, w, y


# ===========================================================================
#  Lectura de los ficheros de inicio (formato Fortran de ancho fijo)
# ===========================================================================
def read_fixed(path, ncols, width, count, start_index):
    """Lee `count` numeros escritos como `(<ncols>F<width>.x)`, devolviendo un
    dict {indice_fortran: valor} comenzando en `start_index`."""
    with open(path) as fh:
        text = fh.read()
    # Los registros estan separados por saltos de linea; cada linea tiene hasta
    # ncols campos de ancho fijo. Tokenizamos por espacios (suficiente aqui,
    # ya que los valores van separados por blancos en estos ficheros).
    vals = [float(tok) for tok in text.split()]
    out = {}
    for n in range(count):
        out[start_index + n] = vals[n]
    return out


# ===========================================================================
#  Programa principal (MULTINEPH)
# ===========================================================================
def main(argv=None):
    ap = argparse.ArgumentParser(description="Port a Python del modelo MULTINEPH.")
    ap.add_argument("--stoptime", type=float, default=1600.0,
                    help="Tiempo final de integracion (s). Original: 1600.")
    ap.add_argument("--dt", type=float, default=2.0e-3, help="Paso temporal (s).")
    ap.add_argument("--n-outer", type=int, default=11,
                    help="Numero de simulaciones del bucle externo (ii). Original: 11.")
    ap.add_argument("--datadir", default=".",
                    help="Carpeta con tgfout6.dat, tgfchl6.dat, (ranpres2.dat).")
    ap.add_argument("--outdir", default=".", help="Carpeta de salida.")
    args = ap.parse_args(argv)

    conv1 = 7.50061682704e-4
    conv2 = 1.66666666667e-8

    # ---- Parametros (data del programa principal) ----
    lp, md, off, intv = 0.6, 1.8, 4, 0.25
    tgfmax, dtgf, tpnacl, ras0 = 0.455, 0.91, 0.044, 0.045
    stoptime, dt, dz = args.stoptime, args.dt, 0.025
    xp, xdl, xal, xd = 1.0, 1.3, 1.6, 1.95
    startprt, forfr = 0.0, 1.0
    x0 = [0.0, 35.1, 106.9, 55.0, 0.209, 0.59, 81.5] + [0.0] * 9  # 1-based 1..15
    Td = 10.0

    initpq = os.path.join(args.datadir, "tgfout6.dat")
    initchl = os.path.join(args.datadir, "tgfchl6.dat")
    ranpres = os.path.join(args.datadir, "ranpres2.dat")
    outpq = os.path.join(args.outdir, "tgfout7.dat")
    outchl = os.path.join(args.outdir, "tgfchl7.dat")
    endout = False

    st = State()
    st.xp, st.xdl, st.xal, st.xd = xp, xdl, xal, xd
    st.Td = Td
    st.fb_k, st.ramax, st.dras, st.tpnacl = 0.0, tgfmax, dtgf, tpnacl

    idum = 0
    randinit(idum)  # resultados no usados (el bucle fija xgm, xtaum, k)

    inr = 100
    output_files = []

    for ii, dreab in enumerate([-0.5], start=1):
        st.dreab = dreab

        xgm = 0.06
        xtaum = 8.0
        st.fb_k = 200.0  # k = 200

        nr = "%3d" % inr
        print(" file=%3d Td=%5.2f k=%6.2f gm=%6.4f taum=%6.3f"
              % (inr, Td, st.fb_k, xgm, xtaum))

        # ---- Indices espaciales ----
        r = nint(xd / dz)
        ilp = nint(lp / dz)
        imd = nint(md / dz)

        # ---- Parametros glomerulares ----
        st.pa = 106.0
        ras1 = ras0
        ras2 = ras1
        st.kf, st.ca, st.ha, st.res, st.rv, st.ks = 2.5, 57.0, 0.5, 0.0298, 0.0702, 3.3

        # ---- Solucion glomerular inicial ----
        x = np.array(x0, dtype=np.float64)  # 1-based 1..15

        n = 6
        ntrial = 30
        tolx = 5.0e-7
        tolf = 5.0e-7

        # ---- Funcion miogenica inicial ----
        st.ap = 106.0 / conv1
        st.pg = x[3] / conv1
        init(st.ap, st.pg, xgm, xtaum, st)

        st.x1 = st.x2 = 0.0
        y1 = y2 = z1 = z2 = 0.0
        st.y1 = y1; st.y2 = y2; st.z1 = z1; st.z2 = z2

        # ---- Arrays tubulares (1-based; q/nacl con indice 0) ----
        p = np.zeros((NP + 1, 3), dtype=np.float64)
        q = np.zeros((NP + 1, 3), dtype=np.float64)
        nacl = np.full((NP + 1, 3), 0.15, dtype=np.float64)
        rad = st.rad

        # ---- Lee presion/flujo y cloruro iniciales ----
        pq_vals = [float(t) for t in open(initpq).read().split()]
        for i in range(1, r + 2):                 # p(i,1), i=1..r+1
            p[i, 1] = pq_vals[i - 1]
        base = r + 1
        for i in range(0, r + 1):                 # q(i,1), i=0..r
            q[i, 1] = pq_vals[base + i]

        chl_vals = [float(t) for t in open(initchl).read().split()]
        lo = nint(1.0 / dz)
        for n2, i in enumerate(range(lo, r + 1)):  # nacl(i,1), i=1/dz..r
            nacl[i, 1] = chl_vals[n2]
        for i in range(lo, r + 1):
            nacl[i, 2] = nacl[i, 1]

        # ---- Conversion de unidades ----
        for i in range(1, r + 2):
            q[i - 1, 1] = q[i - 1, 1] * conv2
            q[i - 1, 2] = q[i - 1, 1]
            p[i, 1] = p[i, 1] / conv1
            p[i, 2] = p[i, 1]

        # ---- Presiones aleatorias (fichero opcional) ----
        ranap = np.zeros(1701, dtype=np.float64)  # 1..1700
        if os.path.exists(ranpres):
            rv_vals = [float(t) for t in open(ranpres).read().split()]
            for j in range(1, min(1700, len(rv_vals)) + 1):
                ranap[j] = rv_vals[j - 1]
        else:
            if ii == 1:
                print("  [aviso] %s no encontrado; se usan ceros "
                      "(no afecta: 'pa=pa+dpa' esta comentado en el original)."
                      % os.path.basename(ranpres))

        # ---- Radio tubular inicial ----
        radius(p, dz, r, st)

        # ---- Inicializacion del lazo temporal ----
        next_ = 1
        stvar = ranap[next_]
        mpa = st.pa
        indt = nint(forfr / dt)
        dpa = stvar / indt

        st.time = 0.0
        icount = 0
        acount = 0

        out_path = os.path.join(args.outdir, "timgrad" + nr)
        fout = open(out_path, "w")
        output_files.append(out_path)

        while st.time <= stoptime:
            # ---- Actualiza la presion arterial ----
            if acount == indt:
                next_ += 1
                stvar = ranap[next_] if next_ <= 1700 else 0.0
                dpa = ((mpa + stvar) - st.pa) / indt
                acount = 0
            # pa = pa + dpa   (comentado en el original)
            st.ap = st.pa / conv1

            st.time += dt
            icount += 1
            acount += 1

            # ---- Lazo de iteracion sobre la resistencia aferente ----
            itstep = 0
            euknorm = 1.0
            st.ras = 1.0
            ras = 1.0

            while abs((ras2 - ras) / ras) >= 1.0e-6 and itstep <= 30:
                ras = ras2
                st.ras = ras

                nephron(x, p, q, nacl, dt, dz, r, st)
                st.pg = x[3] / conv1

                z2, y2, x2 = tgfdelay3(nacl, dt, imd, st)
                st.z2, st.y2, st.x2 = z2, y2, x2

                ras2 = myog(st.nsegments, dt, st)

                itstep += 1

            if itstep > 30:
                print("PAUSE: itstep exceeds maxstep")

            # ---- Avanza del nivel temporal n al n+1 ----
            ras1 = ras2
            st.x1 = st.x2
            st.y1 = st.y2
            st.z1 = st.z2

            for i in range(1, st.nsegments + 1):
                st.xmyo1[i] = st.xmyo2[i]
                st.tension1[i] = st.tension2[i]
                st.vesrad1[i] = st.vesrad2[i]

            for i in range(1, r + 2):
                q[i - 1, 1] = q[i - 1, 2]
                p[i, 1] = p[i, 2]

            for j in range(lo, r + 1):
                nacl[j, 1] = nacl[j, 2]

            # ---- Salida ----
            if icount == nint(intv / dt):
                if st.time >= startprt:
                    fout.write("%8.3f  %8.3f  %7.3f  %8.3f  %7.5f  %7.1f\n" % (
                        st.time,
                        q[ilp, 1] / conv2,
                        p[ilp, 1] * conv1,
                        x[2],
                        rad[ilp],
                        nacl[imd, 1] * 1000.0,
                    ))
                icount = 0

        # ---- Solucion final a fichero (si endout) ----
        if endout:
            with open(outpq, "w") as f60:
                f60.write(" ".join("%7.2f" % (p[i, 1] * conv1) for i in range(1, r + 2)) + "\n")
                f60.write(" ".join("%7.2f" % (q[i, 1] / conv2) for i in range(0, r + 1)) + "\n")
            with open(outchl, "w") as f50:
                f50.write(" ".join("%6.3f" % nacl[i, 1] for i in range(lo, r + 1)) + "\n")

        fout.close()
        inr += 1

    return output_files


if __name__ == "__main__":
    files = main()
    print("Ficheros de salida:", files)
