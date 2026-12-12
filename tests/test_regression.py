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
#part for small values. The methods brute and ramaswami of waitdist stop at a tenth of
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
#generator, servers, the points at which waitdist is evaluated, and the points of the moment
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
        "meanwaitingtime(type='actual', method='little')": 0.45502399663667875,
        "meanwaitingtime(type='actual', method='asmussen')": 0.4550239966384115,
        "meanwaitingtime(type='actual', method='ramaswami')": 0.45502399659421916,
        "varwaitingtime(type='actual', method='asmussen')": 0.5492287012451895,
        "waitmoment(3, type='actual', method='asmussen')": 1.8980472914335398,
        "waitmgf(-1, type='actual', method='asmussen')": 0.750981358381829,
        "waitmgf(0.5, type='actual', method='asmussen')": 1.3901215275506658,
        "varwaitingtime(type='actual', method='ramaswami')": 0.5492287012088783,
        "waitmoment(3, type='actual', method='ramaswami')": 1.8980472912367712,
        "waitmgf(-1, type='actual', method='ramaswami')": 0.7509813583813625,
        "waitmgf(0.5, type='actual', method='ramaswami')": 1.3901215275118575,
        "meanresponse(type='actual')": 1.1494684410811233,
        "meanoccupancy(type='actual')": 6.65603965846545,
        "meanqueuelength(type='actual')": 2.5970048460600834,
        "probwait(type='actual')": 0.5628019014321022,
        "probempty(type='actual')": 0.008370532213598472,
        "probk(1, type='actual')": 0.04262433618160251,
        "probk(5, type='actual')": 0.1061267965477372,
        "probk(13, type='actual')": 0.020398395271813353,
        "waitdist(1, type='actual', method='asmussen')": 0.16296471883975272,
        "waitdist(10, type='actual', method='asmussen')": 3.5524284829335784e-06,
        "waitdist(1, type='actual', method='ramaswami')": 0.16296471883974614,
        "waitdist(10, type='actual', method='ramaswami')": 3.5524284828107666e-06,
        "waitdist(1, type='actual', method='brute')": 0.16296471872807353,
        "waitdist(10, type='actual', method='brute')": 3.5523419451627157e-06,
        "meanwaitingtime(type='virtual', method='little')": 0.47847407586669644,
        "meanwaitingtime(type='virtual', method='asmussen')": 0.47847407586669644,
        "meanwaitingtime(type='virtual', method='ramaswami')": 0.47847407581851964,
        "varwaitingtime(type='virtual', method='asmussen')": 0.5652567638754334,
        "waitmoment(3, type='virtual', method='asmussen')": 1.9925817337873561,
        "waitmgf(-1, type='virtual', method='asmussen')": 0.7379070558885606,
        "waitmgf(0.5, type='virtual', method='asmussen')": 1.4099740989895135,
        "varwaitingtime(type='virtual', method='ramaswami')": 0.5652567638381957,
        "waitmoment(3, type='virtual', method='ramaswami')": 1.9925817335732257,
        "waitmgf(-1, type='virtual', method='ramaswami')": 0.7379070558890424,
        "waitmgf(0.5, type='virtual', method='ramaswami')": 1.4099740989472331,
        "meanresponse(type='virtual')": 1.172918520311141,
        "meanoccupancy(type='virtual')": 6.89681064648674,
        "meanqueuelength(type='virtual')": 2.7301439798200726,
        "probwait(type='virtual')": 0.5956031940355245,
        "probempty(type='virtual')": 0.005795529654989106,
        "probk(1, type='virtual')": 0.03325001422443434,
        "probk(5, type='virtual')": 0.11415457891678851,
        "probk(13, type='virtual')": 0.02142207874296783,
        "waitdist(1, type='virtual', method='asmussen')": 0.17110356840841,
        "waitdist(10, type='virtual', method='asmussen')": 3.7289217126312835e-06,
        "waitdist(1, type='virtual', method='ramaswami')": 0.17110356840775298,
        "waitdist(10, type='virtual', method='ramaswami')": 3.728921712448332e-06,
        "waitdist(1, type='virtual', method='brute')": 0.17110356829053203,
        "waitdist(10, type='virtual', method='brute')": 3.728830875400852e-06,
    },
    "G2/G3/2": {
        "meanwaitingtime(type='actual', method='little')": 2.3790779200845775,
        "meanwaitingtime(type='actual', method='asmussen')": 2.3790779200930503,
        "meanwaitingtime(type='actual', method='ramaswami')": 2.379077919860477,
        "varwaitingtime(type='actual', method='asmussen')": 9.730215048866864,
        "waitmoment(3, type='actual', method='asmussen')": 149.37034171432163,
        "waitmgf(-1, type='actual', method='asmussen')": 0.4379323698567174,
        "waitmgf(0.15, type='actual', method='asmussen')": 1.6932392409928636,
        "varwaitingtime(type='actual', method='ramaswami')": 9.730215048429466,
        "waitmoment(3, type='actual', method='ramaswami')": 149.37034169887175,
        "waitmgf(-1, type='actual', method='ramaswami')": 0.437932369855344,
        "waitmgf(0.15, type='actual', method='ramaswami')": 1.6932392409229249,
        "meanresponse(type='actual')": 3.5006163816230393,
        "meanoccupancy(type='actual')": 5.1114170339395955,
        "meanqueuelength(type='actual')": 3.473564472888508,
        "probwait(type='actual')": 0.7375936186676809,
        "probempty(type='actual')": 0.09974105761659377,
        "probk(1, type='actual')": 0.16266532371572537,
        "probk(2, type='actual')": 0.13022980096979955,
        "probk(7, type='actual')": 0.04917744240514682,
        "waitdist(1, type='actual', method='asmussen')": 0.539749222696802,
        "waitdist(10, type='actual', method='asmussen')": 0.03341994087241307,
        "waitdist(1, type='actual', method='ramaswami')": 0.5397492226980087,
        "waitdist(10, type='actual', method='ramaswami')": 0.03341994087222272,
        "waitdist(1, type='actual', method='brute')": 0.5397492224636866,
        "waitdist(10, type='actual', method='brute')": 0.033419940773978925,
        "meanwaitingtime(type='virtual', method='little')": 2.38150896888215,
        "meanwaitingtime(type='virtual', method='asmussen')": 2.38150896888215,
        "meanwaitingtime(type='virtual', method='ramaswami')": 2.381508968641862,
        "varwaitingtime(type='virtual', method='asmussen')": 9.73434609572347,
        "waitmoment(3, type='virtual', method='asmussen')": 149.52274352328456,
        "waitmgf(-1, type='virtual', method='asmussen')": 0.43735592490695807,
        "waitmgf(0.15, type='virtual', method='asmussen')": 1.6939471209979253,
        "varwaitingtime(type='virtual', method='ramaswami')": 9.734346095273999,
        "waitmoment(3, type='virtual', method='ramaswami')": 149.52274350734902,
        "waitmgf(-1, type='virtual', method='ramaswami')": 0.4373559249073492,
        "waitmgf(0.15, type='virtual', method='ramaswami')": 1.6939471209257357,
        "meanresponse(type='virtual')": 3.5030474304206116,
        "meanoccupancy(type='virtual')": 5.116285480833673,
        "meanqueuelength(type='virtual')": 3.4771138832005364,
        "probwait(type='virtual')": 0.7383615736635201,
        "probempty(type='virtual')": 0.09918997603666199,
        "probk(1, type='virtual')": 0.16244845029981797,
        "probk(2, type='virtual')": 0.1303741068101457,
        "probk(7, type='virtual')": 0.0492276320287598,
        "waitdist(1, type='virtual', method='asmussen')": 0.5403001946668328,
        "waitdist(10, type='virtual', method='asmussen')": 0.033454038758939486,
        "waitdist(1, type='virtual', method='ramaswami')": 0.5403001946663439,
        "waitdist(10, type='virtual', method='ramaswami')": 0.03345403875864387,
        "waitdist(1, type='virtual', method='brute')": 0.5403001944317827,
        "waitdist(10, type='virtual', method='brute')": 0.03345403866029984,
    },
    "C3/C2/1": {
        "meanwaitingtime(type='actual', method='little')": 3.513860365762861,
        "meanwaitingtime(type='actual', method='asmussen')": 3.5138603657628615,
        "meanwaitingtime(type='actual', method='ramaswami')": 3.513860365460507,
        "varwaitingtime(type='actual', method='asmussen')": 20.961649099724028,
        "waitmoment(3, type='actual', method='asmussen')": 473.90154397693817,
        "waitmgf(-1, type='actual', method='asmussen')": 0.3869353223969362,
        "waitmgf(0.1, type='actual', method='asmussen')": 1.6681733053516172,
        "varwaitingtime(type='actual', method='ramaswami')": 20.961649098815386,
        "waitmoment(3, type='actual', method='ramaswami')": 473.90154393321177,
        "waitmgf(-1, type='actual', method='ramaswami')": 0.3869353223969364,
        "waitmgf(0.1, type='actual', method='ramaswami')": 1.668173305289253,
        "meanresponse(type='actual')": 4.680527032429527,
        "meanoccupancy(type='actual')": 2.9885170654704667,
        "meanqueuelength(type='actual')": 2.2440612117756102,
        "probwait(type='actual')": 0.7444558536948563,
        "probempty(type='actual')": 0.2555441463051436,
        "probk(1, type='actual')": 0.1867718539346445,
        "probk(5, type='actual')": 0.05871178501795703,
        "waitdist(1, type='actual', method='asmussen')": 0.6005113126989698,
        "waitdist(10, type='actual', method='asmussen')": 0.0898913544548473,
        "waitdist(1, type='actual', method='ramaswami')": 0.6005113126989695,
        "waitdist(10, type='actual', method='ramaswami')": 0.0898913544548474,
        "waitdist(1, type='actual', method='brute')": 0.6005113125355149,
        "waitdist(10, type='actual', method='brute')": 0.08989135436309095,
        "meanwaitingtime(type='virtual', method='little')": 3.6681876918896337,
        "meanwaitingtime(type='virtual', method='asmussen')": 3.6681876918896337,
        "meanwaitingtime(type='virtual', method='ramaswami')": 3.668187691574039,
        "varwaitingtime(type='virtual', method='asmussen')": 21.312093660904853,
        "waitmoment(3, type='virtual', method='asmussen')": 494.6486223227746,
        "waitmgf(-1, type='virtual', method='asmussen')": 0.35979922574113277,
        "waitmgf(0.1, type='virtual', method='asmussen')": 1.6974775262746729,
        "varwaitingtime(type='virtual', method='ramaswami')": 21.31209366005382,
        "waitmoment(3, type='virtual', method='ramaswami')": 494.64862227713496,
        "waitmgf(-1, type='virtual', method='ramaswami')": 0.3597992257411331,
        "waitmgf(0.1, type='virtual', method='ramaswami')": 1.6974775262095783,
        "meanresponse(type='virtual')": 4.8348543585563,
        "meanoccupancy(type='virtual')": 3.1203513549530184,
        "meanqueuelength(type='virtual')": 2.3425735771752407,
        "probwait(type='virtual')": 0.7777777777777779,
        "probempty(type='virtual')": 0.22222222222222215,
        "probk(1, type='virtual')": 0.19548014342074296,
        "probk(5, type='virtual')": 0.06128494546786904,
        "waitdist(1, type='virtual', method='asmussen')": 0.6269705074701263,
        "waitdist(10, type='virtual', method='asmussen')": 0.09382646455430277,
        "waitdist(1, type='virtual', method='ramaswami')": 0.626970507470126,
        "waitdist(10, type='virtual', method='ramaswami')": 0.09382646455430296,
        "waitdist(1, type='virtual', method='brute')": 0.6269705072995158,
        "waitdist(10, type='virtual', method='brute')": 0.09382646445852978,
    },
    "H2(5)/H2/15": {
        "meanwaitingtime(type='actual', method='little')": 2.195076594756914,
        "meanwaitingtime(type='actual', method='asmussen')": 2.1950765947457738,
        "meanwaitingtime(type='actual', method='ramaswami')": 2.195076594596773,
        "varwaitingtime(type='actual', method='asmussen')": 9.441375711903849,
        "waitmoment(3, type='actual', method='asmussen')": 140.76019920043163,
        "waitmgf(-1, type='actual', method='asmussen')": 0.4714183199912989,
        "waitmgf(0.15, type='actual', method='asmussen')": 1.6462875439807316,
        "varwaitingtime(type='actual', method='ramaswami')": 9.441375711678884,
        "waitmoment(3, type='actual', method='ramaswami')": 140.76019919253233,
        "waitmgf(-1, type='actual', method='ramaswami')": 0.47141831997688055,
        "waitmgf(0.15, type='actual', method='ramaswami')": 1.6462875439403524,
        "meanresponse(type='actual')": 3.195076594756914,
        "meanoccupancy(type='actual')": 44.93008278306512,
        "meanqueuelength(type='actual')": 30.981725584035615,
        "probwait(type='actual')": 0.757872998133339,
        "probempty(type='actual')": 1.7735226446256673e-05,
        "probk(1, type='actual')": 0.00012476889569012882,
        "probk(15, type='actual')": 0.03040059467403728,
        "probk(33, type='actual')": 0.010295267562951077,
        "waitdist(1, type='actual', method='asmussen')": 0.49096107250706855,
        "waitdist(10, type='actual', method='asmussen')": 0.03152083696308827,
        "waitdist(1, type='actual', method='ramaswami')": 0.4909610725208696,
        "waitdist(10, type='actual', method='ramaswami')": 0.03152083696446167,
        "waitdist(1, type='actual', method='brute')": 0.49096107209922946,
        "waitdist(10, type='actual', method='brute')": 0.03152083679398575,
        "meanwaitingtime(type='virtual', method='little')": 2.1007156540521876,
        "meanwaitingtime(type='virtual', method='asmussen')": 2.1007156540521876,
        "meanwaitingtime(type='virtual', method='ramaswami')": 2.100715653851831,
        "varwaitingtime(type='virtual', method='asmussen')": 9.266234637921498,
        "waitmoment(3, type='virtual', method='asmussen')": 135.06753396452592,
        "waitmgf(-1, type='virtual', method='asmussen')": 0.49691353645894004,
        "waitmgf(0.15, type='virtual', method='asmussen')": 1.6192723041225945,
        "varwaitingtime(type='virtual', method='ramaswami')": 9.266234637531333,
        "waitmoment(3, type='virtual', method='ramaswami')": 135.0675339531066,
        "waitmgf(-1, type='virtual', method='ramaswami')": 0.4969135364589282,
        "waitmgf(0.15, type='virtual', method='ramaswami')": 1.619272304066345,
        "meanresponse(type='virtual')": 3.1007156540521876,
        "meanoccupancy(type='virtual')": 43.133534029218346,
        "meanqueuelength(type='virtual')": 29.633534029218346,
        "probwait(type='virtual')": 0.709498338905176,
        "probempty(type='virtual')": 8.70153357422434e-05,
        "probk(1, type='virtual')": 0.0005236097232533187,
        "probk(15, type='virtual')": 0.02604222357246425,
        "probk(33, type='virtual')": 0.009750747899641206,
        "waitdist(1, type='virtual', method='asmussen')": 0.4700923702071187,
        "waitdist(10, type='virtual', method='asmussen')": 0.030247345306778084,
        "waitdist(1, type='virtual', method='ramaswami')": 0.47009237020712596,
        "waitdist(10, type='virtual', method='ramaswami')": 0.03024734530723612,
        "waitdist(1, type='virtual', method='brute')": 0.47009236979846036,
        "waitdist(10, type='virtual', method='brute')": 0.03024734513951105,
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
            values["meanwaitingtime(type='%s', method='%s')" % (kind, method)] = mdl.meanwaitingtime(type=kind, method=method)
        for method in ("asmussen", "ramaswami"):
            values["varwaitingtime(type='%s', method='%s')" % (kind, method)] = mdl.varwaitingtime(type=kind, method=method)
            values["waitmoment(3, type='%s', method='%s')" % (kind, method)] = mdl.waitmoment(3, type=kind, method=method)
            for point in mgfPoints:
                values["waitmgf(%g, type='%s', method='%s')" % (point, kind, method)] = mdl.waitmgf(point, type=kind, method=method)
        for name in ("meanresponse", "meanoccupancy", "meanqueuelength", "probwait", "probempty"):
            values["%s(type='%s')" % (name, kind)] = getattr(mdl, name)(type=kind)
        for k in (1, servers, 2 * servers + 3):
            values["probk(%d, type='%s')" % (k, kind)] = mdl.probk(k, type=kind)
        for method in ("asmussen", "ramaswami", "brute"):
            for point in waitPoints:
                values["waitdist(%g, type='%s', method='%s')" % (point, kind, method)] = mdl.waitdist(point, type=kind, method=method)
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
