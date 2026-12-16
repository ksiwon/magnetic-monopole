"""Offline regression tests on selected reported quantities and document links."""
from pathlib import Path
import csv
import json
import re
from statistics import median
from math import isclose

R=Path(__file__).resolve().parents[1]
D=R/'data'
docs=R/'docs'
def read(p):
    return p.read_text(encoding='utf8')
def rows(f):
    return list(csv.DictReader(read(D/f).splitlines()))
a,b,c,d=(json.loads(read(next(D.glob(str(n)+'_*.json')))) for n in range(15,19))
ko,en,audit,html,guide=map(read,(docs/'REPORT_ko.md',docs/'manuscript_en.md',docs/'AUDIT_ko.md',
                               docs/'site/index.html',R/'README.md'))
tests={}
def match(tag,value,rounded,token=None,texts=(ko,en),rtol=.005):
    assert isclose(value,rounded,rel_tol=rtol),(tag,value,rounded)
    if token:
        assert all(token in t for t in texts),(tag,token)
    tests[tag]=value

match('aligned threshold',b['b'],.20809836,'0.20809836')
match('4.5 Gyr mass',b['m45'],1.394e8,'1.394')
match('age mass',b['m138'],2.440e8,'2.440')
match('initial microns',b['initial_m']*1e6,2.147,'2.147')
match('arrival microns',b['current_m']*1e6,.702,'0.702')
match('halo',a['halo0.001']['pair_F_same_speed'],2.52e-47,'2.52')
match('BPO23',b['BPO23_m11'],7.52e10,'7.52')
match('Maxwell',b['C15'],16.69,'16.69')
for i,(rate,token) in enumerate([(8.89e-6,'8.89×10⁻⁶'),(.0114,'0.0114'),(7.06e-7,'7.06×10⁻⁷'),(9.07e-4,'9.07×10⁻⁴')]):
    match('inflow '+str(i),b['supply'][i]['events_km2_10yr'],rate,token)
for s in (ko,guide):
    assert '7×10⁻⁷~9×10⁻⁴' in s
for i,row in enumerate(c['survival']):
    for j in (1,3):
        token=f'{row[j]:.4f}'
        match(f'survival {i} {j}',row[j],float(token),token)
match('He impulse',c['0.0002']['He_transport_A2'],.00638,'0.00638')
match('He scattering',c['0.0002']['exact_A2'],.00655,'0.00655')
match('mean scale',c['laws'][1]['I_eV'],6380,'6380')
match('alternative channel',c['laws'][2]['I_eV'],160,'160')
match('drift 1',c['laws'][1]['exact_m']*100,3.15,'3.15')
match('drift 2',c['laws'][4]['exact_m']*1000,.447,'0.447')
match('retention',c['erosion'][1][2],8.69e-5,'8.69')
match('capture fraction',c['capture_1pct_cm2'],6.62e-26,'6.62')
match('timing',d['timing']['d0'],.84291,'0.84291')
match('timing mass',d['timing']['m_time'],5.01e7,'5.01')
match('solar',d['solar']['fp'],5.29e11,'5.29')
match('solar population',d['solar']['N90'],7.42e17,'7.42')
match('solar loss',d['solar_loss'][1][2],1.44,'1.44')
for name,k,lo,hi,mid in [('atomic','nuclear + atomic',1704,13004,5480),('nuclear','nuclear only',186,1058,None)]:
    v=[float(r['critical_Eb0_eV']) for r in rows('14_critical_binding.csv') if r['noise_terms']==k]
    assert len(v)==24
    match(name+' lo',min(v),lo,str(lo),(audit,))
    match(name+' hi',max(v),hi,str(hi),(audit,))
    if mid:
        match(name+' median',median(v),mid,str(mid),(audit,))
sep=rows('14_separation.csv')[1]
for new,old in [('R_m','range_m_tail'),('field_m','field_drift_m_tail')]:
    match('comparison '+new,c['laws'][1][new],float(sep[old]),rtol=2e-5)
# Check the rows in the retained orbit ensemble table against two source files.
cdf={float(r['b']):r for r in rows('02_threshold_cdf.csv')}
scan={(r['ensemble'],float(r['ramp_periods']),float(r['b_max'])):float(r['fraction']) for r in rows('03b_dissociation_scan.csv')}
for f in (.16,.17,.18,.19,.20,.25):
    values=[scan['circular',200,f],float(cdf[f]['fraction_dissociated_circular_isotropic']),
            scan['microcanonical',200,f],float(cdf[f]['fraction_dissociated_microcanonical']),scan['circular',0,f]]
    assert '| '+f'{f:.2f} | '+' | '.join(f'{v:.3f}' for v in values)+' |' in ko,f
assert [int(v) for v in re.findall(r'^## (\d+)\.',ko,re.M)]==list(range(19))
sections=set(re.findall(r'^##+ (\d+(?:\.\d+)?)',ko,re.M))
for t in (ko,audit,guide):
    for number in re.findall(r'§(\d+(?:\.\d+)?)',t):
        assert number in sections,number
for path in [R/'README.md',docs/'REPORT_ko.md',docs/'manuscript_en.md',docs/'AUDIT_ko.md',R/'refs/M_primary_ko.md']:
    for url in re.findall(r'\]\(([^)]+)\)',read(path)):
        assert url.startswith('https://') or (path.parent/url).exists(),url
for t in (ko,en,html):
    assert '@@' not in t and '\ufffd' not in t
assert all(f'id="sec-{n}"' in html for n in range(19))
assert '$' not in html and 'fonts.googleapis' not in html and '14_fate_map' not in html
images=re.findall(r'<img src="([^"]+)"',html)
assert 'figures/18_searches.png' in images
assert all((docs/'site'/src).read_bytes()==(R/src).read_bytes() for src in images)
assert len(re.findall(r'^\| [1-7]\. .*?\*\*(?:유지|수정|기각|미해결)\*\*',audit,re.M))==7
rapid=json.loads(read(D/'20_timescales.json'))
match('short orbit',next(t['orbits'] for t in rapid['times'] if t['mass']==1e10 and t['E_eV']==3 and t['w']==1),.0281,'0.0281')
match('short survival',rapid['first_passage'][0]['frozen'],.6974,'0.6974')
for i,v in enumerate(rapid['finite'][-3:]):
    match('rapid '+str(i),v['survival'],v['frozen'],f"{v['survival']:.4f}",rtol=.025)
summary=dict(numbers=tests,orbit_rows=6,headings=19,images=images,mathml=html.count('<math '),verdicts=7)
(D/'19_checks.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf8')
print(len(tests),'numeric comparisons, 6 ensemble rows, links, sections, HTML and 7 verdicts passed')
