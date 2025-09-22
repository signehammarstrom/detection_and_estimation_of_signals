#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import numpy as np
import sys
import matplotlib.pyplot as plt

try:
    assert sys.version_info >= (3,0)
except AssertionError:
    print("This script requires python version 3.4.3 or higher")
    raise

Ts = 0.1
Trange = np.arange(-15, 15 + Ts, Ts)

s1 = np.exp(-0.1 * Trange**2)
s2 = np.exp(-0.1 * Trange**2) * np.cos(Trange)

energy_1 = np.sum(np.abs(s1)**2)
energy_2 = np.sum(np.abs(s2)**2)
s1 = s1 / np.sqrt(energy_1)
s2 = s2 / np.sqrt(energy_2)


######## 1 #########
plt.figure()
plt.plot(Trange, s1)
plt.savefig("s1_plot.png")

plt.figure()
plt.plot(Trange, s2)
plt.savefig("s2_plot.png")

####### 2 #########
T = np.random.uniform(-5, 5)

alpha1 = 1
alpha2 = 1
s1_D = alpha1 * np.exp(-0.1 * (Trange - T)**2)
s2_D = alpha2 * np.exp(-0.1 * (Trange - T)**2) * np.cos(Trange - T)
s1_D = s1_D / np.sqrt(energy_1)
s2_D = s2_D / np.sqrt(energy_2)

e = np.random.normal(-15, 15)
x1 = s1_D + e
x2 = s2_D + e