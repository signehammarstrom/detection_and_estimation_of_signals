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
Trange = np.arrange(-15, 15+ Ts, Ts)

s1 = np.exp(-0.1 * Trange**2)
s2 = np.exp(-0.1 * Trange**2) * np.cos(Trange)

e1 = np.sum(np.abs(s1)**2)
e2 = np.sum(np.abs(s2)**2)
s1 = s1 / np.sqrt(e1)
s2 = s2 / np.sqrt(e2)