import sys as _sys, pathlib as _pl
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parent.parent / 'src'))   # run from anywhere
import sys, json, glob
import rdflib
from rdflib.namespace import RDF, RDFS, OWL
import paths
ONTO = sys.argv[1] if len(sys.argv) > 1 else str(paths.ONTOLOGY)
KGD = sys.argv[2] if len(sys.argv) > 2 else str(paths.KG)
onto = rdflib.Graph(); onto.parse(ONTO, format='turtle')
declared = set(onto.subjects())
X = 'https://cwrusdle.bitbucket.io/xrdsim/'
G2 = 'https://cwrusdle.bitbucket.io/xrdsim/gsas2#'
bad_p, bad_c, n_trip = set(), set(), 0
for f in sorted(glob.glob(f'{KGD}/pattern_*/kg.jsonld'))[:3]:
    g = rdflib.Graph(); g.parse(f, format='json-ld'); n_trip += len(g)
    for s, p, o in g:
        if str(p).startswith(X) and not str(p).startswith(G2) and p not in declared:
            bad_p.add(str(p).replace(X, 'xrdsim:'))
        if p == RDF.type and str(o).startswith(X) and o not in declared:
            bad_c.add(str(o).replace(X, 'xrdsim:'))
    # instances of xrdsim individuals referenced via governedBy must exist in the ontology
    for o in g.objects(None, rdflib.URIRef(X + 'governedBy')):
        if o not in declared: bad_c.add('governedBy target ' + str(o).replace(X, 'xrdsim:'))
print('triples (3 KGs):', n_trip)
print('undeclared properties:', sorted(bad_p))
print('undeclared classes/individuals:', sorted(bad_c))
