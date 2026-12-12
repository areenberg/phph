# -*- coding: utf-8 -*-

"""
In this program, we evaluate four PH/PH/C queues and compare the output with values frozen from
an earlier version of phph, so that a change to the code that changes the results is noticed.
The frozen values are not known to be exact, only to be what phph gave when they were frozen,
after passing the other tests. When a change of the results is intended, run this program with
the argument freeze, check the new values, and paste them in place of the old ones.
"""

#--------------------------------
#   PREAMPLE
#--------------------------------

import os
import sys
import math
import numpy as np

#Load phph from the src-folder so the test can be run without installing
sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src")
)

import phph

#--------------------------------
#   PARAMETERS
#--------------------------------

#Largest difference allowed from a frozen value, relative to the value plus an absolute
#part for small values. The methods brute and ramaswami of waitDist stop at a tenth of
#the model's eps of 1e-9, so a different rounding can move them by up to about 1e-10.
#The largest difference measured between Python 3.10 with NumPy 1.24 and Python 3.14 with
#NumPy 2.5 is 2.7e-13 (relative), and 7.1e-12 between phph before and after the sparse
#blocks were introduced
relTol = 1e-9
absTol = 1e-9

#--------------------------------
#   PH/PH/C QUEUES
#--------------------------------

#Each queue: arrival initial distribution and generator, service initial distribution and
#generator, servers, the points at which waitDist is evaluated, and the points of the moment
#generating function (below the decay rate of the waiting time)
balancedProb = (1 + math.sqrt(4 / 6)) / 2
serviceProb = (24 + math.sqrt(468)) / 54
queues = {
    #the example of the README, load 0.83
    "E2/H3/5": (
        np.array([1.0, 0.0]), np.array([[-12.0, 12.0], [0.0, -12.0]]),
        np.array([1/3, 1/2, 1/6]), np.diag([-2.0, -1.0, -6.0]),
        5, (1.0, 10.0), (-1.0, 0.5)),
    #inter-arrival and service times with cycles between the phases, load 0.82
    "G2/G3/2": (
        np.array([0.6, 0.4]), np.array([[-2.4, 0.8], [2.0, -3.2]]),
        np.array([0.5, 0.3, 0.2]), np.array([[-3.0, 1.0, 1.0], [2.0, -5.0, 1.5], [0.5, 1.0, -2.0]]),
        2, (1.0, 10.0), (-1.0, 0.15)),
    #a single server, load 0.78
    "C3/C2/1": (
        np.array([1.0, 0.0, 0.0]), np.array([[-1.2, 0.8, 0.0], [0.0, -1.6, 0.6], [0.0, 0.0, -1.0]]),
        np.array([1.0, 0.0]), np.array([[-1.5, 0.6], [0.0, -0.8]]),
        1, (1.0, 10.0), (-1.0, 0.1)),
    #the H2(5) queue of de Smit (1983), load 0.9
    "H2(5)/H2/15": (
        np.array([balancedProb, 1 - balancedProb]), np.diag([-2 * balancedProb * 13.5, -2 * (1 - balancedProb) * 13.5]),
        np.array([serviceProb, 1 - serviceProb]), np.diag([-3 * serviceProb, -1.5 * (1 - serviceProb)]),
        15, (1.0, 10.0), (-1.0, 0.15)),
}

#--------------------------------
#   FROZEN VALUES
#--------------------------------

frozen = {
    "E2/H3/5": {
        "meanWaitingTime(type='actual', method='little')": 0.45502399663667875,
        "meanWaitingTime(type='actual', method='asmussen')": 0.4550239966384115,
        "meanWaitingTime(type='actual', method='ramaswami')": 0.45502399659421916,
        "varWaitingTime(type='actual', method='asmussen')": 0.5492287012451895,
        "waitMoment(3, type='actual', method='asmussen')": 1.8980472914335398,
        "waitMGF(-1, type='actual', method='asmussen')": 0.750981358381829,
        "waitMGF(0.5, type='actual', method='asmussen')": 1.3901215275506658,
        "varWaitingTime(type='actual', method='ramaswami')": 0.5492287012088783,
        "waitMoment(3, type='actual', method='ramaswami')": 1.8980472912367712,
        "waitMGF(-1, type='actual', method='ramaswami')": 0.7509813583813625,
        "waitMGF(0.5, type='actual', method='ramaswami')": 1.3901215275118575,
        "meanResponse(type='actual')": 1.1494684410811233,
        "meanOccupancy(type='actual')": 6.65603965846545,
        "meanQueueLength(type='actual')": 2.5970048460600834,
        "probWait(type='actual')": 0.5628019014321022,
        "probEmpty(type='actual')": 0.008370532213598472,
        "probK(1, type='actual')": 0.04262433618160251,
        "probK(5, type='actual')": 0.1061267965477372,
        "probK(13, type='actual')": 0.020398395271813353,
        "waitDist(1, type='actual', method='asmussen')": 0.16296471883975272,
        "waitDist(10, type='actual', method='asmussen')": 3.5524284829335784e-06,
        "waitDist(1, type='actual', method='ramaswami')": 0.16296471883974614,
        "waitDist(10, type='actual', method='ramaswami')": 3.5524284828107666e-06,
        "waitDist(1, type='actual', method='brute')": 0.16296471872807353,
        "waitDist(10, type='actual', method='brute')": 3.5523419451627157e-06,
        "meanWaitingTime(type='virtual', method='little')": 0.47847407586669644,
        "meanWaitingTime(type='virtual', method='asmussen')": 0.47847407586669644,
        "meanWaitingTime(type='virtual', method='ramaswami')": 0.47847407581851964,
        "varWaitingTime(type='virtual', method='asmussen')": 0.5652567638754334,
        "waitMoment(3, type='virtual', method='asmussen')": 1.9925817337873561,
        "waitMGF(-1, type='virtual', method='asmussen')": 0.7379070558885606,
        "waitMGF(0.5, type='virtual', method='asmussen')": 1.4099740989895135,
        "varWaitingTime(type='virtual', method='ramaswami')": 0.5652567638381957,
        "waitMoment(3, type='virtual', method='ramaswami')": 1.9925817335732257,
        "waitMGF(-1, type='virtual', method='ramaswami')": 0.7379070558890424,
        "waitMGF(0.5, type='virtual', method='ramaswami')": 1.4099740989472331,
        "meanResponse(type='virtual')": 1.172918520311141,
        "meanOccupancy(type='virtual')": 6.89681064648674,
        "meanQueueLength(type='virtual')": 2.7301439798200726,
        "probWait(type='virtual')": 0.5956031940355245,
        "probEmpty(type='virtual')": 0.005795529654989106,
        "probK(1, type='virtual')": 0.03325001422443434,
        "probK(5, type='virtual')": 0.11415457891678851,
        "probK(13, type='virtual')": 0.02142207874296783,
        "waitDist(1, type='virtual', method='asmussen')": 0.17110356840841,
        "waitDist(10, type='virtual', method='asmussen')": 3.7289217126312835e-06,
        "waitDist(1, type='virtual', method='ramaswami')": 0.17110356840775298,
        "waitDist(10, type='virtual', method='ramaswami')": 3.728921712448332e-06,
        "waitDist(1, type='virtual', method='brute')": 0.17110356829053203,
        "waitDist(10, type='virtual', method='brute')": 3.728830875400852e-06,
    },
    "G2/G3/2": {
        "meanWaitingTime(type='actual', method='little')": 2.3790779200845775,
        "meanWaitingTime(type='actual', method='asmussen')": 2.3790779200930503,
        "meanWaitingTime(type='actual', method='ramaswami')": 2.379077919860477,
        "varWaitingTime(type='actual', method='asmussen')": 9.730215048866864,
        "waitMoment(3, type='actual', method='asmussen')": 149.37034171432163,
        "waitMGF(-1, type='actual', method='asmussen')": 0.4379323698567174,
        "waitMGF(0.15, type='actual', method='asmussen')": 1.6932392409928636,
        "varWaitingTime(type='actual', method='ramaswami')": 9.730215048429466,
        "waitMoment(3, type='actual', method='ramaswami')": 149.37034169887175,
        "waitMGF(-1, type='actual', method='ramaswami')": 0.437932369855344,
        "waitMGF(0.15, type='actual', method='ramaswami')": 1.6932392409229249,
        "meanResponse(type='actual')": 3.5006163816230393,
        "meanOccupancy(type='actual')": 5.1114170339395955,
        "meanQueueLength(type='actual')": 3.473564472888508,
        "probWait(type='actual')": 0.7375936186676809,
        "probEmpty(type='actual')": 0.09974105761659377,
        "probK(1, type='actual')": 0.16266532371572537,
        "probK(2, type='actual')": 0.13022980096979955,
        "probK(7, type='actual')": 0.04917744240514682,
        "waitDist(1, type='actual', method='asmussen')": 0.539749222696802,
        "waitDist(10, type='actual', method='asmussen')": 0.03341994087241307,
        "waitDist(1, type='actual', method='ramaswami')": 0.5397492226980087,
        "waitDist(10, type='actual', method='ramaswami')": 0.03341994087222272,
        "waitDist(1, type='actual', method='brute')": 0.5397492224636866,
        "waitDist(10, type='actual', method='brute')": 0.033419940773978925,
        "meanWaitingTime(type='virtual', method='little')": 2.38150896888215,
        "meanWaitingTime(type='virtual', method='asmussen')": 2.38150896888215,
        "meanWaitingTime(type='virtual', method='ramaswami')": 2.381508968641862,
        "varWaitingTime(type='virtual', method='asmussen')": 9.73434609572347,
        "waitMoment(3, type='virtual', method='asmussen')": 149.52274352328456,
        "waitMGF(-1, type='virtual', method='asmussen')": 0.43735592490695807,
        "waitMGF(0.15, type='virtual', method='asmussen')": 1.6939471209979253,
        "varWaitingTime(type='virtual', method='ramaswami')": 9.734346095273999,
        "waitMoment(3, type='virtual', method='ramaswami')": 149.52274350734902,
        "waitMGF(-1, type='virtual', method='ramaswami')": 0.4373559249073492,
        "waitMGF(0.15, type='virtual', method='ramaswami')": 1.6939471209257357,
        "meanResponse(type='virtual')": 3.5030474304206116,
        "meanOccupancy(type='virtual')": 5.116285480833673,
        "meanQueueLength(type='virtual')": 3.4771138832005364,
        "probWait(type='virtual')": 0.7383615736635201,
        "probEmpty(type='virtual')": 0.09918997603666199,
        "probK(1, type='virtual')": 0.16244845029981797,
        "probK(2, type='virtual')": 0.1303741068101457,
        "probK(7, type='virtual')": 0.0492276320287598,
        "waitDist(1, type='virtual', method='asmussen')": 0.5403001946668328,
        "waitDist(10, type='virtual', method='asmussen')": 0.033454038758939486,
        "waitDist(1, type='virtual', method='ramaswami')": 0.5403001946663439,
        "waitDist(10, type='virtual', method='ramaswami')": 0.03345403875864387,
        "waitDist(1, type='virtual', method='brute')": 0.5403001944317827,
        "waitDist(10, type='virtual', method='brute')": 0.03345403866029984,
    },
    "C3/C2/1": {
        "meanWaitingTime(type='actual', method='little')": 3.513860365762861,
        "meanWaitingTime(type='actual', method='asmussen')": 3.5138603657628615,
        "meanWaitingTime(type='actual', method='ramaswami')": 3.513860365460507,
        "varWaitingTime(type='actual', method='asmussen')": 20.961649099724028,
        "waitMoment(3, type='actual', method='asmussen')": 473.90154397693817,
        "waitMGF(-1, type='actual', method='asmussen')": 0.3869353223969362,
        "waitMGF(0.1, type='actual', method='asmussen')": 1.6681733053516172,
        "varWaitingTime(type='actual', method='ramaswami')": 20.961649098815386,
        "waitMoment(3, type='actual', method='ramaswami')": 473.90154393321177,
        "waitMGF(-1, type='actual', method='ramaswami')": 0.3869353223969364,
        "waitMGF(0.1, type='actual', method='ramaswami')": 1.668173305289253,
        "meanResponse(type='actual')": 4.680527032429527,
        "meanOccupancy(type='actual')": 2.9885170654704667,
        "meanQueueLength(type='actual')": 2.2440612117756102,
        "probWait(type='actual')": 0.7444558536948563,
        "probEmpty(type='actual')": 0.2555441463051436,
        "probK(1, type='actual')": 0.1867718539346445,
        "probK(5, type='actual')": 0.05871178501795703,
        "waitDist(1, type='actual', method='asmussen')": 0.6005113126989698,
        "waitDist(10, type='actual', method='asmussen')": 0.0898913544548473,
        "waitDist(1, type='actual', method='ramaswami')": 0.6005113126989695,
        "waitDist(10, type='actual', method='ramaswami')": 0.0898913544548474,
        "waitDist(1, type='actual', method='brute')": 0.6005113125355149,
        "waitDist(10, type='actual', method='brute')": 0.08989135436309095,
        "meanWaitingTime(type='virtual', method='little')": 3.6681876918896337,
        "meanWaitingTime(type='virtual', method='asmussen')": 3.6681876918896337,
        "meanWaitingTime(type='virtual', method='ramaswami')": 3.668187691574039,
        "varWaitingTime(type='virtual', method='asmussen')": 21.312093660904853,
        "waitMoment(3, type='virtual', method='asmussen')": 494.6486223227746,
        "waitMGF(-1, type='virtual', method='asmussen')": 0.35979922574113277,
        "waitMGF(0.1, type='virtual', method='asmussen')": 1.6974775262746729,
        "varWaitingTime(type='virtual', method='ramaswami')": 21.31209366005382,
        "waitMoment(3, type='virtual', method='ramaswami')": 494.64862227713496,
        "waitMGF(-1, type='virtual', method='ramaswami')": 0.3597992257411331,
        "waitMGF(0.1, type='virtual', method='ramaswami')": 1.6974775262095783,
        "meanResponse(type='virtual')": 4.8348543585563,
        "meanOccupancy(type='virtual')": 3.1203513549530184,
        "meanQueueLength(type='virtual')": 2.3425735771752407,
        "probWait(type='virtual')": 0.7777777777777779,
        "probEmpty(type='virtual')": 0.22222222222222215,
        "probK(1, type='virtual')": 0.19548014342074296,
        "probK(5, type='virtual')": 0.06128494546786904,
        "waitDist(1, type='virtual', method='asmussen')": 0.6269705074701263,
        "waitDist(10, type='virtual', method='asmussen')": 0.09382646455430277,
        "waitDist(1, type='virtual', method='ramaswami')": 0.626970507470126,
        "waitDist(10, type='virtual', method='ramaswami')": 0.09382646455430296,
        "waitDist(1, type='virtual', method='brute')": 0.6269705072995158,
        "waitDist(10, type='virtual', method='brute')": 0.09382646445852978,
    },
    "H2(5)/H2/15": {
        "meanWaitingTime(type='actual', method='little')": 2.195076594756914,
        "meanWaitingTime(type='actual', method='asmussen')": 2.1950765947457738,
        "meanWaitingTime(type='actual', method='ramaswami')": 2.195076594596773,
        "varWaitingTime(type='actual', method='asmussen')": 9.441375711903849,
        "waitMoment(3, type='actual', method='asmussen')": 140.76019920043163,
        "waitMGF(-1, type='actual', method='asmussen')": 0.4714183199912989,
        "waitMGF(0.15, type='actual', method='asmussen')": 1.6462875439807316,
        "varWaitingTime(type='actual', method='ramaswami')": 9.441375711678884,
        "waitMoment(3, type='actual', method='ramaswami')": 140.76019919253233,
        "waitMGF(-1, type='actual', method='ramaswami')": 0.47141831997688055,
        "waitMGF(0.15, type='actual', method='ramaswami')": 1.6462875439403524,
        "meanResponse(type='actual')": 3.195076594756914,
        "meanOccupancy(type='actual')": 44.93008278306512,
        "meanQueueLength(type='actual')": 30.981725584035615,
        "probWait(type='actual')": 0.757872998133339,
        "probEmpty(type='actual')": 1.7735226446256673e-05,
        "probK(1, type='actual')": 0.00012476889569012882,
        "probK(15, type='actual')": 0.03040059467403728,
        "probK(33, type='actual')": 0.010295267562951077,
        "waitDist(1, type='actual', method='asmussen')": 0.49096107250706855,
        "waitDist(10, type='actual', method='asmussen')": 0.03152083696308827,
        "waitDist(1, type='actual', method='ramaswami')": 0.4909610725208696,
        "waitDist(10, type='actual', method='ramaswami')": 0.03152083696446167,
        "waitDist(1, type='actual', method='brute')": 0.49096107209922946,
        "waitDist(10, type='actual', method='brute')": 0.03152083679398575,
        "meanWaitingTime(type='virtual', method='little')": 2.1007156540521876,
        "meanWaitingTime(type='virtual', method='asmussen')": 2.1007156540521876,
        "meanWaitingTime(type='virtual', method='ramaswami')": 2.100715653851831,
        "varWaitingTime(type='virtual', method='asmussen')": 9.266234637921498,
        "waitMoment(3, type='virtual', method='asmussen')": 135.06753396452592,
        "waitMGF(-1, type='virtual', method='asmussen')": 0.49691353645894004,
        "waitMGF(0.15, type='virtual', method='asmussen')": 1.6192723041225945,
        "varWaitingTime(type='virtual', method='ramaswami')": 9.266234637531333,
        "waitMoment(3, type='virtual', method='ramaswami')": 135.0675339531066,
        "waitMGF(-1, type='virtual', method='ramaswami')": 0.4969135364589282,
        "waitMGF(0.15, type='virtual', method='ramaswami')": 1.619272304066345,
        "meanResponse(type='virtual')": 3.1007156540521876,
        "meanOccupancy(type='virtual')": 43.133534029218346,
        "meanQueueLength(type='virtual')": 29.633534029218346,
        "probWait(type='virtual')": 0.709498338905176,
        "probEmpty(type='virtual')": 8.70153357422434e-05,
        "probK(1, type='virtual')": 0.0005236097232533187,
        "probK(15, type='virtual')": 0.02604222357246425,
        "probK(33, type='virtual')": 0.009750747899641206,
        "waitDist(1, type='virtual', method='asmussen')": 0.4700923702071187,
        "waitDist(10, type='virtual', method='asmussen')": 0.030247345306778084,
        "waitDist(1, type='virtual', method='ramaswami')": 0.47009237020712596,
        "waitDist(10, type='virtual', method='ramaswami')": 0.03024734530723612,
        "waitDist(1, type='virtual', method='brute')": 0.47009236979846036,
        "waitDist(10, type='virtual', method='brute')": 0.03024734513951105,
    },
}

#--------------------------------
#   FUNCTIONS
#--------------------------------

def metrics(mdl, servers, waitPoints, mgfPoints):
    #the metrics of the model, by name
    values = {}
    for kind in ("actual", "virtual"):
        for method in ("little", "asmussen", "ramaswami"):
            values["meanWaitingTime(type='%s', method='%s')" % (kind, method)] = mdl.meanWaitingTime(type=kind, method=method)
        for method in ("asmussen", "ramaswami"):
            values["varWaitingTime(type='%s', method='%s')" % (kind, method)] = mdl.varWaitingTime(type=kind, method=method)
            values["waitMoment(3, type='%s', method='%s')" % (kind, method)] = mdl.waitMoment(3, type=kind, method=method)
            for point in mgfPoints:
                values["waitMGF(%g, type='%s', method='%s')" % (point, kind, method)] = mdl.waitMGF(point, type=kind, method=method)
        for name in ("meanResponse", "meanOccupancy", "meanQueueLength", "probWait", "probEmpty"):
            values["%s(type='%s')" % (name, kind)] = getattr(mdl, name)(type=kind)
        for k in (1, servers, 2 * servers + 3):
            values["probK(%d, type='%s')" % (k, kind)] = mdl.probK(k, type=kind)
        for method in ("asmussen", "ramaswami", "brute"):
            for point in waitPoints:
                values["waitDist(%g, type='%s', method='%s')" % (point, kind, method)] = mdl.waitDist(point, type=kind, method=method)
    return {name: float(np.ravel(value)[0]) for name, value in values.items()}

#--------------------------------
#   VALIDATION
#--------------------------------

freeze = len(sys.argv) > 1 and sys.argv[1] == "freeze"
if freeze:
    print("frozen = {")

for label, (arrInit, arrGen, serInit, serGen, servers, waitPoints, mgfPoints) in queues.items():
    try:
        mdl = phph.model(arrInit, arrGen, serInit, serGen, servers)
        values = metrics(mdl, servers, waitPoints, mgfPoints)
    except Exception as error:
        sys.exit("Validation test failed. %s: phph raised %s: %s" % (label, type(error).__name__, error))

    if freeze:
        print('    "%s": {' % label)
        for name, value in values.items():
            print("        %r: %r," % (name, value))
        print("    },")
        continue

    if label not in frozen or set(values) != set(frozen[label]):
        sys.exit("Validation test failed. %s: the metrics differ from the frozen ones. Run with the argument freeze to see them." % label)
    for name, value in values.items():
        if not abs(value - frozen[label][name]) <= relTol * abs(frozen[label][name]) + absTol:
            sys.exit("Validation test failed. %s: %s is %r, not %r as frozen." % (label, name, value, frozen[label][name]))

if freeze:
    print("}")
elif set(frozen) != set(queues):
    sys.exit("Validation test failed. The frozen values are not for the queues of the test.")
else:
    print("test_regression passed!")
