# -*- coding: utf-8 -*-

"""
In this program, we compare phph with exact results published for PH/PH/C queues: The GI/H2/15
queues of de Smit (1983), and M/H2/C queues from the tables of Groenevelt, van Hoorn and Tijms (1984).
A published value is replicated when phph differs from it by at most one unit in its last printed
digit. Ramaswami and Lucantoni (1985) also solve de Smit's queues, but their table is less accurate
than his (their E[C] of the H2(5) queue is 44.90133, where de Smit and phph give 44.930), so it is
not used.

de Smit, J.H.A. (1983). A numerical solution for the multi-server queue with hyper-exponential
service times. Operations Research Letters 2(5), 217-224.

Ramaswami, V. and Lucantoni, D.M. (1985). Algorithms for the multi-server queue with phase type
service. Stochastic Models 1(3), 393-417.

Groenevelt, H., van Hoorn, M.H. and Tijms, H.C. (1984). Tables for M/G/c queuing systems with
phase-type service. European Journal of Operational Research 16, 257-269.
"""

#--------------------------------
#   PREAMPLE
#--------------------------------

import os
import sys
import math
from decimal import Decimal
import numpy as np

#Load phph from the src-folder so the test can be run without installing
sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src")
)

import phph

#--------------------------------
#   PARAMETERS
#--------------------------------

#Largest difference allowed, in units of the last printed digit. Rounding alone allows half
#a unit, but the published tables are themselves off by up to one unit in a few places (de
#Smit's E[C*] of the H2(5) queue is 43.133, where his E[Q*] of 29.634 plus the load of 13.5
#gives 43.134 and phph gives 43.13353, and his P(C=0) of the E2 queue is 0.3800e-6, where
#Ramaswami and Lucantoni find 3.7987e-7 and phph 3.7990e-7). The largest difference measured
#is 0.98 units
maxUnits = 1.0

#Probability left out of the distribution of the number of customers when summing it to
#get its variance
tailProb = 1e-13

#--------------------------------
#   DE SMIT (1983)
#--------------------------------

#GI/H2/15 queues with load 0.9 and E[S]=1. The service time is hyper-exponential with
#squared coefficient of variation 5, where the two branches contribute 1/3 and 2/3 of the
#mean (de Smit's r_S = 0.5). Then p1/mu1 = 1/3, p2/mu2 = 2/3 and E[S^2] = 6, which gives
#27 p1^2 - 24 p1 + 1 = 0
deSmitServers = 15
deSmitArrivalRate = 0.9 * deSmitServers
serviceProb = (24 + math.sqrt(468)) / 54
deSmitServiceInit = np.array([serviceProb, 1 - serviceProb])
deSmitServiceGen = np.diag([-3 * serviceProb, -1.5 * (1 - serviceProb)])

def erlang(phases, rate):
    #initial distribution and generator of the Erlang distribution with the given number
    #of phases and mean 1/rate
    gen = np.diag(-np.ones(phases)) + np.diag(np.ones(phases - 1), 1)
    return np.eye(phases)[0], gen * rate * phases

def balancedH2(cs2, rate):
    #initial distribution and generator of the hyper-exponential distribution with mean
    #1/rate, squared coefficient of variation cs2 and balanced means (both branches
    #contribute half of the mean)
    prob = (1 + math.sqrt((cs2 - 1) / (cs2 + 1))) / 2
    return np.array([prob, 1 - prob]), np.diag([-2 * prob * rate, -2 * (1 - prob) * rate])

#Inter-arrival time distributions (de Smit's deterministic arrivals are not phase-type)
deSmitArrivals = {
    "E5": erlang(5, deSmitArrivalRate),
    "E2": erlang(2, deSmitArrivalRate),
    "M": erlang(1, deSmitArrivalRate),
    "H2(2)": balancedH2(2.0, deSmitArrivalRate),
    "H2(5)": balancedH2(5.0, deSmitArrivalRate),
}

#Tables 2 and 3: the waiting time observed by the customers (actual) and by Poisson
#arrivals (virtual). gammaP is the percentile with P(W > gammaP) = p
waitColumns = ("EW", "VarW", "P(W=0)", "gamma0.01", "gamma0.05", "gamma0.10")
deSmitWait = {
    "actual": {
        "E5":    ("0.8943", "2.3966", "0.4346", "7.0550", "4.1200", "2.8563"),
        "E2":    ("0.9777", "2.7162", "0.4099", "7.4924", "4.4048", "3.0753"),
        "M":     ("1.1161", "3.2913", "0.3751", "8.2209", "4.8783", "3.4390"),
        "H2(2)": ("1.3850", "4.5571", "0.3267", "9.6305", "5.7922", "4.1392"),
        "H2(5)": ("2.1951", "9.4414", "0.2421", "13.7846", "8.4791", "6.1941"),
    },
    "virtual": {
        "E5":    ("0.9125", "2.4193", "0.4123", "7.0846", "4.1496", "2.8859"),
        "E2":    ("0.9887", "2.7309", "0.3966", "7.5108", "4.4232", "3.0937"),
        "M":     ("1.1161", "3.2913", "0.3751", "8.2209", "4.8783", "3.4390"),
        "H2(2)": ("1.3627", "4.5224", "0.3445", "9.5954", "5.7570", "4.1041"),
        "H2(5)": ("2.1007", "9.2662", "0.2905", "13.6487", "8.3431", "6.0582"),
    },
}

#Tables 4 and 5: the number of customers waiting (Q) and in the system (C) at arrival
#epochs (actual) and in continuous time (virtual)
numberColumns = ("EQ", "VarQ", "P(Q=0)", "EC", "VarC", "P(C=0)")
deSmitNumber = {
    "actual": {
        "E5":    ("11.866", "434.98", "0.4787", "25.194", "480.21", "0.1620e-6"),
        "E2":    ("13.055", "498.89", "0.4536", "26.454", "546.31", "0.3800e-6"),
        "M":     ("15.067", "614.90", "0.4174", "28.567", "665.74", "0.9876e-6"),
        "H2(2)": ("19.006", "873.75", "0.3657", "32.662", "930.42", "3.5649e-6"),
        "H2(5)": ("30.982", "1895.74", "0.2725", "44.930", "1966.01", "17.7352e-6"),
    },
    "virtual": {
        "E5":    ("12.088", "439.29", "0.4620", "25.588", "480.45", "0.0725e-6"),
        "E2":    ("13.200", "501.70", "0.4434", "26.700", "546.50", "0.2480e-6"),
        "M":     ("15.067", "614.90", "0.4174", "28.567", "665.74", "0.9876e-6"),
        "H2(2)": ("18.698", "867.00", "0.3809", "32.198", "929.49", "7.4171e-6"),
        "H2(5)": ("29.634", "1860.77", "0.3165", "43.133", "1957.66", "87.0153e-6"),
    },
}

#Misprints in the tables, which are skipped
deSmitMisprints = {
    #phph gives 0.895427. By Little's law, de Smit's own E[Q*] in Table 5 gives
    #E[W] = 12.088/13.5 = 0.8954, and Ramaswami and Lucantoni (1985) find 0.89540
    ("actual", "E5", "EW"),
    #phph gives 0.365567, and so does a truncated Markov chain of the queue solved
    #without phph. Every other value of the queue agrees with phph
    ("actual", "H2(2)", "P(Q=0)"),
}

#--------------------------------
#   GROENEVELT ET AL. (1984)
#--------------------------------

#M/H2/C queues with balanced means, E[S]=1 and load rho, from Table 1: the number of
#servers C, the load, the squared coefficient of variation of the service time, and then
#P(W>0), E[W|W>0] and the coefficient of variation of W given W>0 as printed. A subset of
#the table: C = 2, 5, 10 and 20, loads 0.5, 0.8, 0.95 and 0.99, and cs2 = 2.25 and 9.
#Elsewhere the table is off by more than one unit in four places, where phph agrees with a
#truncated Markov chain of the queue solved without phph: E[W|W>0] and the coefficient of
#variation for C=25, rho=0.7 and cs2=9 (0.2742 and 1.5563, where both give 0.27432 and
#1.55807), the coefficient of variation for C=25, rho=0.7 and cs2=2.25 (1.1179, both
#give 1.11801), and E[W|W>0] for C=15, rho=0.95 and cs2=9 (6.0480, both give 6.04822)
groenevelt = (
    (2, 0.50, 2.25, "0.3378", "1.4970", "1.1965"),
    (2, 0.50, 9.00, "0.3447", "4.0067", "1.5166"),
    (2, 0.80, 2.25, "0.7152", "3.9577", "1.0903"),
    (2, 0.80, 9.00, "0.7226", "11.607", "1.2119"),
    (2, 0.95, 2.25, "0.9269", "16.156", "1.0242"),
    (2, 0.95, 9.00, "0.9293", "49.186", "1.0548"),
    (2, 0.99, 2.25, "0.9853", "81.159", "1.0049"),
    (2, 0.99, 9.00, "0.9858", "249.21", "1.0111"),
    (5, 0.50, 2.25, "0.1341", "0.5306", "1.1813"),
    (5, 0.50, 9.00, "0.1402", "1.1169", "1.6750"),
    (5, 0.80, 2.25, "0.5630", "1.5116", "1.1113"),
    (5, 0.80, 9.00, "0.5776", "4.1090", "1.2996"),
    (5, 0.95, 2.25, "0.8815", "6.3940", "1.0332"),
    (5, 0.95, 9.00, "0.8875", "19.139", "1.0800"),
    (5, 0.99, 2.25, "0.9759", "32.396", "1.0069"),
    (5, 0.99, 9.00, "0.9772", "99.150", "1.0164"),
    (10, 0.50, 2.25, "0.0373", "0.2416", "1.1380"),
    (10, 0.50, 9.00, "0.0393", "0.3997", "1.6690"),
    (10, 0.80, 2.25, "0.4198", "0.7207", "1.1240"),
    (10, 0.80, 9.00, "0.4369", "1.7971", "1.3796"),
    (10, 0.95, 2.25, "0.8317", "3.1600", "1.0422"),
    (10, 0.95, 9.00, "0.8413", "9.2841", "1.1064"),
    (10, 0.99, 2.25, "0.9652", "16.161", "1.0091"),
    (10, 0.99, 9.00, "0.9675", "49.286", "1.0220"),
    (20, 0.50, 2.25, "0.0038", "0.1117", "1.0840"),
    (20, 0.50, 9.00, "0.0040", "0.1449", "1.4459"),
    (20, 0.80, 2.25, "0.2652", "0.3392", "1.1283"),
    (20, 0.80, 9.00, "0.2803", "0.7470", "1.4618"),
    (20, 0.95, 2.25, "0.7642", "1.5547", "1.0536"),
    (20, 0.95, 9.00, "0.7781", "4.4488", "1.1416"),
    (20, 0.99, 2.25, "0.9502", "8.0549", "1.0121"),
    (20, 0.99, 9.00, "0.9537", "24.443", "1.0299"),
)

#--------------------------------
#   FUNCTIONS
#--------------------------------

def unit(published):
    #one unit in the last printed digit of a published value
    return 10.0 ** Decimal(published).as_tuple().exponent

def check(source, name, value, published):
    #fails the test if value differs from the published value by more than maxUnits
    #units in its last printed digit
    if not np.isfinite(value) or not abs(value - float(published)) <= maxUnits * unit(published):
        sys.exit("Validation test failed. %s: %s is %.10g, not %s as published." % (source, name, value, published))

def newModel(source, *args):
    #creates a model and fails the test if phph.model raises
    try:
        return phph.model(*args)
    except Exception as error:
        sys.exit("Validation test failed. %s: phph.model raised %s: %s" % (source, type(error).__name__, error))

def numberDist(source, mdl, kType):
    #P(K=k) for k = 0, 1, ... until less than tailProb is left
    probs = []
    total = 0.0
    while 1.0 - total >= tailProb:
        if len(probs) == 100000:
            sys.exit("Validation test failed. %s: probK(type='%s') sums to %.15g after 100000 values." % (source, kType, total))
        probs.append(float(mdl.probK(len(probs), type=kType)))
        total += probs[-1]
    return np.array(probs)

#--------------------------------
#   VALIDATION
#--------------------------------

#de Smit (1983)
for label, (arrInit, arrGen) in deSmitArrivals.items():
    source = "de Smit (1983), %s/H2/%d" % (label, deSmitServers)
    mdl = newModel(source, arrInit, arrGen, deSmitServiceInit, deSmitServiceGen, deSmitServers)

    for kind in ("actual", "virtual"):
        #Waiting time
        values = {
            "EW": mdl.meanWaitingTime(type=kind),
            "VarW": mdl.varWaitingTime(type=kind),
            "P(W=0)": 1.0 - mdl.probWait(type=kind),
        }
        for name, published in zip(waitColumns, deSmitWait[kind][label]):
            if (kind, label, name) in deSmitMisprints:
                continue
            if name.startswith("gamma"):
                #the percentile is within one unit of the published one when
                #P(W > gamma - unit) >= p >= P(W > gamma + unit)
                prob = float(name[len("gamma"):])
                gamma, width = float(published), maxUnits * unit(published)
                above, below = mdl.waitDist(gamma - width, type=kind), mdl.waitDist(gamma + width, type=kind)
                if not above >= prob >= below:
                    sys.exit("Validation test failed. %s: %s (type='%s') is not %s as published (P(W > %.10g) is %.10g and P(W > %.10g) is %.10g)." % (source, name, kind, published, gamma - width, above, gamma + width, below))
            else:
                check(source, "%s (type='%s')" % (name, kind), float(values[name]), published)

        #Number of customers
        probs = numberDist(source, mdl, kind)
        customers = np.arange(probs.size)
        waiting = np.maximum(customers - deSmitServers, 0)
        values = {
            "EQ": mdl.meanQueueLength(type=kind),
            "VarQ": probs @ waiting**2 - (probs @ waiting) ** 2,
            "P(Q=0)": np.sum(probs[:deSmitServers + 1]),
            "EC": mdl.meanOccupancy(type=kind),
            "VarC": probs @ customers**2 - (probs @ customers) ** 2,
            "P(C=0)": mdl.probEmpty(type=kind),
        }
        for name, published in zip(numberColumns, deSmitNumber[kind][label]):
            if (kind, label, name) in deSmitMisprints:
                continue
            check(source, "%s (type='%s')" % (name, kind), float(values[name]), published)

#Groenevelt et al. (1984)
for servers, load, cs2, probWait, conditionalMean, conditionalCV in groenevelt:
    source = "Groenevelt et al. (1984), M/H2/%d with load %g and cs2 %g" % (servers, load, cs2)
    serInit, serGen = balancedH2(cs2, 1.0)
    mdl = newModel(source, np.array([1.0]), np.array([[-load * servers]]), serInit, serGen, servers)
    prob = mdl.probWait()
    mean = mdl.meanWaitingTime() / prob
    secondMoment = mdl.waitMoment(2) / prob
    check(source, "P(W>0)", float(prob), probWait)
    check(source, "E[W|W>0]", float(mean), conditionalMean)
    check(source, "the coefficient of variation of W given W>0", float(math.sqrt(secondMoment - mean**2) / mean), conditionalCV)

print("test_published passed!")
