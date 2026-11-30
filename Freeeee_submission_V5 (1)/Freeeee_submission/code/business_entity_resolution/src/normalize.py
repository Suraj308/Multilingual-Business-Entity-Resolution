"""Name and address normalisation.

Indic transliteration, accents, legal suffixes, dba/aka, websites, digit typos, street
abbreviations and state/region tables for the US, India and France. All tables are hand-written."""
import re, unicodedata
import numpy as np

# --- Indic scripts -> Latin ---
# Devanagari, Bengali, Gurmukhi, Gujarati, Oriya, Tamil, Telugu, Kannada and Malayalam use the
# same layout inside their Unicode blocks, so one table indexed by that offset covers all of them.
_BLOCKS = [0x0900, 0x0980, 0x0A00, 0x0A80, 0x0B00, 0x0B80, 0x0C00, 0x0C80, 0x0D00]
_VOW = {0x05: 'a', 0x06: 'a', 0x07: 'i', 0x08: 'i', 0x09: 'u', 0x0A: 'u', 0x0B: 'ri', 0x0C: 'li',
        0x0D: 'e', 0x0E: 'e', 0x0F: 'e', 0x10: 'ai', 0x11: 'o', 0x12: 'o', 0x13: 'o', 0x14: 'au'}
_CON = {0x15: 'k', 0x16: 'kh', 0x17: 'g', 0x18: 'gh', 0x19: 'n', 0x1A: 'ch', 0x1B: 'chh', 0x1C: 'j',
        0x1D: 'jh', 0x1E: 'n', 0x1F: 't', 0x20: 'th', 0x21: 'd', 0x22: 'dh', 0x23: 'n', 0x24: 't',
        0x25: 'th', 0x26: 'd', 0x27: 'dh', 0x28: 'n', 0x29: 'n', 0x2A: 'p', 0x2B: 'f', 0x2C: 'b',
        0x2D: 'bh', 0x2E: 'm', 0x2F: 'y', 0x30: 'r', 0x31: 'r', 0x32: 'l', 0x33: 'l', 0x34: 'l',
        0x35: 'v', 0x36: 'sh', 0x37: 'sh', 0x38: 's', 0x39: 'h',
        0x58: 'q', 0x59: 'kh', 0x5A: 'g', 0x5B: 'z', 0x5C: 'd', 0x5D: 'dh', 0x5E: 'f', 0x5F: 'y'}
_MAT = {0x3E: 'a', 0x3F: 'i', 0x40: 'i', 0x41: 'u', 0x42: 'u', 0x43: 'ri', 0x44: 'ri', 0x45: 'e',
        0x46: 'e', 0x47: 'e', 0x48: 'ai', 0x49: 'o', 0x4A: 'o', 0x4B: 'o', 0x4C: 'au', 0x55: '', 0x56: 'ai', 0x57: 'au'}
_NAS = {0x01: 'n', 0x02: 'n', 0x03: 'h'}
_VIRAMA, _NUKTA = 0x4D, 0x3C


def _indic_off(ch):
    """Position of an Indic character inside its Unicode block, None for anything else."""
    o = ord(ch)
    if 0x0900 <= o < 0x0D80:
        b = _BLOCKS[(o - 0x0900) // 0x80]
        return o - b
    return None


def translit(s):
    """Transliterate any Brahmic script characters in s to rough Latin; leave the rest untouched."""
    if not s or all(ord(c) < 0x0900 or ord(c) >= 0x0D80 for c in s):
        return s
    out, pend = [], False  # pend = consonant waiting for its inherent vowel
    for ch in s:
        off = _indic_off(ch)
        if off is None:
            if pend:
                pend = False  # word-final schwa deletion
            if ch in '\u200c\u200d':
                continue
            out.append(ch)
            continue
        if off in _CON:
            if pend:
                out.append('a')
            out.append(_CON[off]); pend = True
        elif off in _MAT:
            out.append(_MAT[off]); pend = False
        elif off == _VIRAMA:
            pend = False
        elif off == _NUKTA:
            continue
        elif off in _VOW:
            if pend:
                out.append('a'); pend = False
            out.append(_VOW[off])
        elif off in _NAS:
            if pend:
                out.append('a'); pend = False
            out.append(_NAS[off])
        elif 0x66 <= off <= 0x6F:
            if pend:
                out.append('a'); pend = False
            out.append(str(off - 0x66))
        elif off == 0x64 or off == 0x65:
            pend = False; out.append(' ')
        # everything else (signs we do not model) is dropped
    return ''.join(out)


def ascii_fold(s):
    """Remove accents (NFKD, then drop combining marks)."""
    s = unicodedata.normalize('NFKD', s)
    return ''.join(c for c in s if not unicodedata.combining(c))


def base_clean(s):
    """NFKC, transliteration, accent removal, lowercase."""
    s = unicodedata.normalize('NFKC', s or '')
    s = translit(s)
    s = ascii_fold(s).lower()
    return s

# --- business names ---
LEGAL = set('''inc incorporated llc l.l.c llp lp pllc pc corp corporation co company ltd limited pvt private
plc gmbh sarl sas sasu eurl sa sci snc scop the and of a an & pvtltd privatelimited ltda pty'''.split())
# Indian legal words as they come out of translit()
LEGAL |= set('praivet praiveta limited limitd limitad pra li pvt'.split())
_web_re = re.compile(r'(?:https?://)?(?:www\.)?([a-z0-9\-]+)\.(?:co\.in|com|in|net|org|fr|co|biz|info|us)\b')
_dba_re = re.compile(r'^(.*?)\b(?:dba|aka|d/b/a|t/a)\b:?(.*)$')
_nonalnum = re.compile(r'[^a-z0-9 ]+')
_digit_word = str.maketrans({'0': 'o', '1': 'l', '3': 'e', '5': 's'})


def norm_name(raw, allow_dba=True):
    """Return (clean_name, core_tokens(list), website_core(str), had_dba(int))."""
    s = base_clean(raw)
    web = ''
    m = _web_re.search(s)
    if m:
        web = m.group(1).replace('-', '')
        s = _web_re.sub(' ', s)
    s = s.replace('|', ' ')
    dba = 0
    m = _dba_re.match(s)
    if allow_dba and m and m.group(2).strip():
        s = m.group(2); dba = 1
    s = s.replace('&', ' and ').replace("'", '').replace('.', '')
    s = _nonalnum.sub(' ', s)
    toks = []
    for t in s.split():
        # fix digit-for-letter typos inside mostly-alphabetic words (F0ods -> foods)
        if any(c.isdigit() for c in t) and sum(c.isalpha() for c in t) >= max(2, len(t) - 1):
            t = t.translate(_digit_word)
        toks.append(t)
    clean = ' '.join(toks)
    core = [t for t in toks if t not in LEGAL]
    if not core:
        core = toks[:]
    if not clean and web:
        clean = web
    return clean, core, web, dba

# --- addresses ---
US_STATES = {'alabama': 'al', 'alaska': 'ak', 'arizona': 'az', 'arkansas': 'ar', 'california': 'ca', 'colorado': 'co',
             'connecticut': 'ct', 'delaware': 'de', 'florida': 'fl', 'georgia': 'ga', 'hawaii': 'hi', 'idaho': 'id',
             'illinois': 'il', 'indiana': 'in', 'iowa': 'ia', 'kansas': 'ks', 'kentucky': 'ky', 'louisiana': 'la',
             'maine': 'me', 'maryland': 'md', 'massachusetts': 'ma', 'michigan': 'mi', 'minnesota': 'mn',
             'mississippi': 'ms', 'missouri': 'mo', 'montana': 'mt', 'nebraska': 'ne', 'nevada': 'nv',
             'new hampshire': 'nh', 'new jersey': 'nj', 'new mexico': 'nm', 'new york': 'ny', 'north carolina': 'nc',
             'north dakota': 'nd', 'ohio': 'oh', 'oklahoma': 'ok', 'oregon': 'or', 'pennsylvania': 'pa',
             'rhode island': 'ri', 'south carolina': 'sc', 'south dakota': 'sd', 'tennessee': 'tn', 'texas': 'tx',
             'utah': 'ut', 'vermont': 'vt', 'virginia': 'va', 'washington': 'wa', 'west virginia': 'wv',
             'wisconsin': 'wi', 'wyoming': 'wy', 'district of columbia': 'dc'}
IN_STATES = {'andhra pradesh': 'ap', 'arunachal pradesh': 'ar', 'assam': 'as', 'bihar': 'br', 'chhattisgarh': 'cg',
             'goa': 'ga', 'gujarat': 'gj', 'haryana': 'hr', 'himachal pradesh': 'hp', 'jharkhand': 'jh',
             'karnataka': 'ka', 'kerala': 'kl', 'madhya pradesh': 'mp', 'maharashtra': 'mh', 'manipur': 'mn',
             'meghalaya': 'ml', 'mizoram': 'mz', 'nagaland': 'nl', 'odisha': 'od', 'orissa': 'od', 'punjab': 'pb',
             'rajasthan': 'rj', 'sikkim': 'sk', 'tamil nadu': 'tn', 'telangana': 'tg', 'tripura': 'tr',
             'uttar pradesh': 'up', 'uttarakhand': 'uk', 'uttaranchal': 'uk', 'west bengal': 'wb', 'delhi': 'dl',
             'new delhi': 'dl', 'jammu and kashmir': 'jk', 'chandigarh': 'ch', 'puducherry': 'py', 'pondicherry': 'py',
             # spellings translit() produces for native-script state names
             'telangaana': 'tg', 'telanganaa': 'tg', 'maharashtr': 'mh', 'maharashtra': 'mh', 'karnatak': 'ka',
             'karnaatak': 'ka', 'tamilnadu': 'tn', 'tamizh nadu': 'tn', 'bihaar': 'br', 'dilli': 'dl',
             'uttar pradesh': 'up', 'gujaraat': 'gj', 'keral': 'kl', 'pashchim bangal': 'wb', 'paschim banga': 'wb',
             'rajasthaan': 'rj', 'panjab': 'pb', 'telangan': 'tg', 'andhrapradesh': 'ap', 'pashchimabang': 'wb',
             'madhy pradesh': 'mp', 'hariyana': 'hr', 'pajab': 'pb', 'tamilnadu': 'tn', 'keralam': 'kl', 'odisha': 'od'}
IN_STATE_ALT = {'ts': 'tg', 'or': 'od', 'ct': 'cg', 'ut': 'uk', 'dl': 'dl'}
CITY_ALIAS = {'bengaluru': 'bangalore', 'bengaluru urban': 'bangalore', 'madras': 'chennai', 'bombay': 'mumbai',
              'calcutta': 'kolkata', 'gurugram': 'gurgaon', 'poona': 'pune', 'mysuru': 'mysore', 'baroda': 'vadodara',
              'cochin': 'kochi', 'trivandrum': 'thiruvananthapuram', 'benares': 'varanasi', 'banaras': 'varanasi',
              'prayagraj': 'allahabad', 'mangaluru': 'mangalore', 'belagavi': 'belgaum', 'kalyan': 'kalyan'}
STREET = {'street': 'st', 'str': 'st', 'saint': 'st', 'road': 'rd', 'avenue': 'ave', 'av': 'ave', 'drive': 'dr',
          'lane': 'ln', 'court': 'ct', 'circle': 'cir', 'boulevard': 'blvd', 'highway': 'hwy', 'parkway': 'pkwy',
          'trail': 'trl', 'tr': 'trl', 'terrace': 'ter', 'square': 'sq', 'place': 'pl', 'apartment': 'apt',
          'suite': 'ste', 'north': 'n', 'south': 's', 'east': 'e', 'west': 'w', 'mount': 'mt', 'fort': 'ft',
          'point': 'pt', 'expressway': 'expy', 'freeway': 'fwy', 'crossing': 'xing', 'heights': 'hts',
          'number': 'no', 'nagar': 'nagar', 'rue': 'rue', 'boulevard': 'blvd', 'bd': 'blvd', 'avenue': 'ave',
          'chemin': 'chem', 'allee': 'all', 'impasse': 'imp', 'route': 'rte', 'first': '1st', 'second': '2nd',
          'third': '3rd', 'fourth': '4th', 'fifth': '5th'}

# France has no training labels: street abbreviations and department -> region, written by hand
FR_STREET = {'r': 'rue', 'bld': 'blvd', 'ch': 'chem', 'qu': 'quai', 'crs': 'cours', 'fg': 'fbg', 'faubourg': 'fbg',
             'sainte': 'st', 'ste': 'st', 'lotissement': 'lot', 'residence': 'res', 'domaine': 'dom', 'cedex': '', 'france': ''}
_FR_REG = {'hdf': 'hauts de france|nord|pas de calais|somme|oise|aisne',
           'naq': 'nouvelle aquitaine|gironde|landes|pyrenees atlantiques|lot et garonne|dordogne|charente maritime|charente|deux sevres|haute vienne|vienne|creuse|correze',
           'pdl': 'pays de la loire|loire atlantique|maine et loire|mayenne|sarthe|vendee',
           'idf': 'ile de france|seine saint denis|seine et marne|hauts de seine|val de marne|val d oise|yvelines|essonne',
           'bre': 'bretagne', 'nor': 'normandie', 'ges': 'grand est', 'bfc': 'bourgogne franche comte',
           'cvl': 'centre val de loire', 'ara': 'auvergne rhone alpes', 'occ': 'occitanie',
           'pac': 'provence alpes cote d azur', 'cor': 'corse'}
FR_REGION = {n: code for code, names in _FR_REG.items() for n in names.split('|')}
_fr_re = re.compile(r'\b(' + '|'.join(sorted(map(re.escape, FR_REGION), key=len, reverse=True)) + r')\b')
ADDR_DROP = set('null none na nil city township cdp town village unit near opp opposite behind beside po box dist district'.split())
_state_re = None


def _build_state_re():
    """Regex for state names and city aliases, longest names first."""
    names = sorted(set(US_STATES) | set(IN_STATES) | set(CITY_ALIAS), key=len, reverse=True)
    return re.compile(r'\b(' + '|'.join(re.escape(n) for n in names) + r')\b')


_frac = re.compile(r'(?<![\d/-])[1-3]/[2-4](?![\d/-])')
_addr_non = re.compile(r'[^a-z0-9 ]+')
_num_re = re.compile(r'\d+')


def norm_addr(raw, country):
    """Return (clean_addr_tokens(list), numbers(list of str), digit_concat(str), state(str))."""
    global _state_re
    if _state_re is None:
        _state_re = _build_state_re()
    s = base_clean(raw)
    s = s.replace('<null>', ' ').replace('1/2', ' ')
    s = _frac.sub(' ', s)
    cty = (country or '').lower()
    state = ''

    def rep(m):
        nonlocal state
        w = m.group(1)
        if w in CITY_ALIAS:
            return ' ' + CITY_ALIAS[w] + ' '
        if cty == 'us' and w in US_STATES:
            state = US_STATES[w]; return ' ' + state + ' '
        if cty == 'india' and w in IN_STATES:
            state = IN_STATES[w]; return ' ' + state + ' '
        return w
    s = _state_re.sub(rep, s)
    if cty == 'france':
        s = s.replace('-', ' ').replace("'", ' ')
        def rep_fr(m):
            nonlocal state
            state = FR_REGION[m.group(1)]; return ' ' + state + ' '
        s = _fr_re.sub(rep_fr, s)
    # numbers: hyphen/slash groups as a whole and as parts
    nums = []
    for grp in re.findall(r'\d[\d\-/]*\d|\d', s):
        parts = [p.lstrip('0') or '0' for p in _num_re.findall(grp)]
        nums.extend(parts)
        if len(parts) > 1:
            nums.append(''.join(parts))
    digit_concat = ''.join(_num_re.findall(s)).lstrip('0')
    comps = []
    for comp in s.split(','):
        comp = _addr_non.sub(' ', comp)
        ct = []
        for t in comp.split():
            if t.isdigit():
                t = t.lstrip('0') or '0'
            elif t[0].isdigit():
                m = re.match(r'^(\d+)([a-z]+)$', t)
                if m and m.group(2) not in ('st', 'nd', 'rd', 'th'):
                    ct.append(m.group(1).lstrip('0') or '0'); t = m.group(2)
            t = STREET.get(t, t)
            if cty == 'india' and t in IN_STATE_ALT:
                t = IN_STATE_ALT[t]
            if cty == 'france':
                t = FR_STREET.get(t, t)
            if not t or t in ADDR_DROP:
                continue
            ct.append(t)
        if ct:
            comps.append(ct)
    toks = [t for c in comps for t in c]
    if not state and toks:
        cand = set(US_STATES.values()) if cty == 'us' else set(IN_STATES.values()) if cty == 'india' else set()
        for t in toks:
            if t in cand:
                state = t
    return toks, nums, digit_concat, state, comps