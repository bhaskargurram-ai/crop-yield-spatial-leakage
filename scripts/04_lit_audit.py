"""Systematic audit of validation designs reported in ML crop-yield studies (abstract-level coding).
Corpus: Semantic Scholar bulk search (2016-2026), two boolean queries; restricted to established
peer-reviewed journals; screened for empirical ML yield prediction with weather/climate/soil predictors.
Output: ./lit/audit_coded.csv
"""
import json, re, pandas as pd, numpy as np

P = json.load(open('./lit/s2_corpus.json'))
VENUES = {  # canonical name : list of lowercase aliases
 'Computers and Electronics in Agriculture': ['comput. electron. agric.', 'computers and electronics in agriculture'],
 'Precision Agriculture': ['precision agriculture'],
 'Agricultural and Forest Meteorology': ['agricultural and forest meteorology'],
 'Field Crops Research': ['field crops research'],
 'Agricultural Systems': ['agricultural systems'],
 'European Journal of Agronomy': ['european journal of agronomy'],
 'Remote Sensing': ['remote. sens.', 'remote sensing'],
 'Remote Sensing of Environment': ['remote sensing of environment'],
 'Int J Appl Earth Obs Geoinf': ['international journal of applied earth observation and geoinformation', 'int. j. appl. earth obs. geoinformation'],
 'ISPRS J Photogramm Remote Sens': ['isprs journal of photogrammetry and remote sensing'],
 'IEEE JSTARS': ['ieee journal of selected topics in applied earth observations and remote sensing'],
 'Frontiers in Plant Science': ['frontiers in plant science'],
 'Scientific Reports': ['scientific reports'],
 'PLOS ONE': ['plos one', 'plos one'],
 'Environmental Research Letters': ['environmental research letters'],
 'Agronomy': ['agronomy'],
 'Agriculture': ['agriculture'],
 'Agronomy Journal': ['agronomy journal'],
 'Agricultural Water Management': ['agricultural water management'],
 'Smart Agricultural Technology': ['smart agricultural technology'],
 'Science of The Total Environment': ['science of the total environment'],
 'Ecological Indicators': ['ecological indicators'],
 'Ecological Informatics': ['ecological informatics'],
 'Environmental Modelling & Software': ['environmental modelling & software', 'environ. model. softw.'],
 'Nature Food': ['nature food'],
 'Earth System Science Data': ['earth system science data'],
 'Plant Methods': ['plant methods'],
 'Sensors': ['sensors (basel, switzerland)', 'sensors'],
 'Heliyon': ['heliyon'],
 'Journal of Hydrology': ['journal of hydrology'],
 'Int J Climatology': ['international journal of climatology'],
 'Climate Risk Management': ['climate risk management'],
 'Weather and Climate Extremes': ['weather and climate extremes'],
 'Crop Science': ['crop science'],
 'Theor Appl Climatol': ['theoretical and applied climatology'],
 'GIScience & Remote Sensing': ['giscience & remote sensing', 'giscience &amp; remote sensing'],
 'Artificial Intelligence in Agriculture': ['artificial intelligence in agriculture'],
 'Journal of Agriculture and Food Research': ['journal of agriculture and food research'],
 'Agricultural Research': ['agricultural research'],
 'Plants': ['plants'],
 'Applied Sciences': ['applied sciences'],
 'Frontiers in Sustainable Food Systems': ['frontiers in sustainable food systems'],
 'Food and Energy Security': ['food and energy security'],
 'Global Change Biology': ['global change biology'],
 'Nature Communications': ['nature communications'],
 'Journal of Agronomy and Crop Science': ['journal of agronomy and crop science'],
}
alias = {a: k for k, v in VENUES.items() for a in v}

def venue(p):
    v = ((p.get('journal') or {}).get('name') or p.get('venue') or '').strip().lower()
    return alias.get(v)

rows = []
for p in P:
    a = p.get('abstract') or ''
    v = venue(p)
    if not a or not v:
        continue
    t = (p['title'] + ' ' + a)
    tl = t.lower()
    # ---------- screening
    if re.search(r'\b(review|survey|meta-analysis|bibliometric)\b', p['title'].lower()):
        continue
    if not re.search(r'yield', tl):
        continue
    if not re.search(r'machine learning|random forest|deep learning|neural network|xgboost|gradient boost|lightgbm|catboost|support vector|svr|lstm|cnn|convolutional|transformer|extra trees|decision tree', tl):
        continue
    if not re.search(r'weather|climat|meteorolog|soil|temperature|precipitation|rainfall', tl):
        continue
    # ---------- input modality
    img = bool(re.search(r'uav|drone|unmanned|hyperspectral|rgb image|sentinel|landsat|modis|satellite|ndvi|remote sensing|remotely sensed', tl))
    # ---------- spatial unit
    unit = 'field/plot' if re.search(r'\bfield[- ]?(scale|level)|within-field|subfield|plot[- ]?(scale|level)|\bplots?\b|\btrials?\b|farm[- ]?level', tl) else \
           'admin (county/district/province)' if re.search(r'county|counties|district|municipal|province|prefecture|department|state[- ]level|regional|sub-national|subnational|national', tl) else 'unclear'
    # ---------- validation coding
    temporal = bool(re.search(r'leave[- ]one[- ]year[- ]out|leave-?\w*-year|year[- ]out|loyo|hold[- ]?out (year|season)|held[- ]out (year|season)|independent (year|season)|out[- ]of[- ]sample year|unseen year|future year|forward|walk[- ]forward|chronolog|temporal (validation|cross|split|hold)|time[- ]series (cross|split)|train(ed|ing)? on .{0,40}(19|20)\d\d.{0,40}test(ed|ing)? on .{0,20}(19|20)\d\d|test(ed|ing)? (on|in|for|with) .{0,25}(the )?(year|season)s? (19|20)\d\d|(19|20)\d\d.{0,15}(as|for) (the )?(test|validation)|hindcast|leave[- ]one[- ]season', tl))
    spatial = bool(re.search(r'spatial (cross|block|validation|hold|split|fold|cv)|leave[- ]one[- ](county|location|site|field|region|state|province|district|farm)[- ]out|leave-?\w*-(location|site|field|region|county)|unseen (location|region|field|site|count)|new (location|region|field|site)s|independent (field|site|location|region)|block(ed)? cross|transferab|out[- ]of[- ](region|domain|distribution)|spatial(ly)? (independent|transfer|extrapol|generaliz|generalis)', tl))
    random_cv = bool(re.search(r'(\d+|ten|five|three)[- ]?fold|k[- ]fold|cross[- ]validation|random(ly)? (split|partition|divided|select|sampl)|train(ing)?[/ -]test split|\b(70|75|80|90)\s?%|\b(70|75|80)\s?[:/]\s?(30|25|20)\b|bootstrap|leave[- ]one[- ]out', tl))
    if temporal and spatial: val = 'temporal + spatial'
    elif temporal: val = 'temporal'
    elif spatial: val = 'spatial/group'
    elif random_cv: val = 'random / unspecified k-fold'
    else: val = 'not stated'
    # ---------- headline R2 (max value stated in abstract)
    r2s = [float(x) for x in re.findall(r'(?:r\s?\^?2|r²|r-squared|coefficient of determination)[^0-9\-]{0,25}?(0?\.\d+|1\.0+)', tl)]
    r2s = [x for x in r2s if 0 < x <= 1]
    rows.append(dict(paperId=p['paperId'], year=p['year'], venue=v, title=p['title'], doi=(p.get('externalIds') or {}).get('DOI'),
                     citations=p.get('citationCount'), imagery=img, unit=unit, validation=val,
                     r2_max=max(r2s) if r2s else np.nan, abstract=a))
df = pd.DataFrame(rows).drop_duplicates('title')
df.to_csv('./lit/audit_coded.csv', index=False)
print(len(df)); print(df.validation.value_counts()); print(df.groupby('validation').r2_max.agg(['count', 'median', 'mean']))
print(df.venue.value_counts().head(15)); print(df.year.value_counts().sort_index().to_dict()); print(df.unit.value_counts())
