"""Question-specific lexical and temporal views for the published ranker."""


import re
import unicodedata
from unicodedata import category, normalize


WORDS = re.compile(r'[^\W\d_]+')


EAST_ASIAN = re.compile(r'[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]+')


INDIC_WORD = re.compile(r'[\u0900-\u0963\u0971-\u097f\u0980-\u09e3\u09f0\u09f1\u09fe]+')


SENTENCE_BOUNDARY = re.compile(r'(?<=[。！？।॥])\s*|(?<=[.!?])\s+|[\r\n]+')


def terms(text):
    # Devanagari and Bengali vowel signs and viramas are part of the word.
    # Stripping combining marks first leaves fragments instead of scope clues.
    features = {
        word for word in INDIC_WORD.findall(normalize('NFC', text))
        if sum(category(char).startswith('L') for char in word) >= 2
    }
    text = INDIC_WORD.sub(' ', text)
    text = normalize('NFC', ''.join(c for c in normalize('NFKD', text.casefold()) if category(c) != 'Mn'))
    for word in WORDS.findall(text):
        for run in EAST_ASIAN.findall(word):
            features.update(run[i:i + 2] for i in range(len(run) - 1))
        features.update(part[:5] for part in EAST_ASIAN.split(word) if len(part) >= 4)
    return features


def sentence_spans(text):
    spans = []
    start = 0
    for boundary in SENTENCE_BOUNDARY.finditer(text):
        if boundary.start() > start:
            spans.append((start, boundary.start()))
        start = boundary.end()
    if start < len(text):
        spans.append((start, len(text)))
    return spans


GENERAL_SCOPE_TERMS = {
    'list', 'final', 'compl', 'which', 'appro', 'admit', 'confi', 'quels', 'quell', 'reten', 'figur',
    'pour', 'dans', 'autor', 'liste', 'lista', 'para', 'estar', 'acept', 'volue', 'habil', 'integ',
    'hangi', 'kesin', 'onayl', 'kabul', 'sonun', 'aller', 'welch', 'stehe', 'freig', 'werde',
}


def split(text):
    return [text[start:end] for start,end in sentence_spans(text)]


GENERIC_ACTIONS = {
    'passe','have','becom','pendi','includ','faile','relea','allow','enter','check','recor',
    'edild','edile','onayl','dogru','redded','kesin','yapil','kalac','olaca',
    'gard','reten','recev','refus','reste','figu','confi','admis',
    'acept','admit','recha','pendi','aprob','queda','recib',
    'zugel','abgel','gepru','durfe','werde','stand','aufge',
}


def topic_words(text):
    return terms(text) | {'number '+part for part in re.findall(r'\d+',text)}


def topic_views(text,questions):
    sentences=split(text)
    if len(sentences)<2 or len(questions)<2:
        return [text]*len(questions)
    descriptors=[topic_words(q['question']) for q in questions]
    distinct=[words.difference(GENERIC_ACTIONS,GENERAL_SCOPE_TERMS,
                              *(other for j,other in enumerate(descriptors) if i!=j))
              for i,words in enumerate(descriptors)]
    owners=[]
    for sentence in sentences:
        words=topic_words(sentence)
        hits=[words & clue for clue in distinct]
        weighted=[sum(3 if word.startswith('number ') else 1 for word in hit) for hit in hits]
        best=max(weighted)
        owners.append(weighted.index(best) if best and weighted.count(best)==1 else None)
    if set(range(len(questions)))-set(owners):
        return [text]*len(questions)
    return [' '.join(s for s,owner in zip(sentences,owners,strict=True) if owner is None or owner==i)
            for i in range(len(questions))]


PERIODS = {
    'en': (r'today(?:[’\x27]s)?|this morning|this afternoon', r'tomorrow(?:[’\x27]s)?', r'next week(?:[’\x27]s)?'),
    'tr': (r'bugün(?:kü)?|bu sabah(?:ki)?|bu öğleden sonra(?:ki)?',r'yarın(?:ki)?',r'gelecek hafta(?:ki)?'),
    'es': (r'hoy|esta mañana|esta tarde',r'mañana(?!\s+(?:pasada|y))',r'la semana (?:que viene|próxima)'),
    'fr': (r"aujourd[’\x27]hui|ce matin|cet après-midi",r'demain',r'la semaine prochaine'),
    'de': (r'heut(?:e|ig(?:e|er|en|em|es))',r'morgen',r'nächste(?:n|r)? woche'),
    'id': (r'hari ini|pagi ini|siang ini',r'besok',r'(?:pekan|minggu) depan'),
    'pt': (r'hoje|esta manhã|esta tarde',r'amanhã',r'(?:na )?próxima semana|semana que vem'),
    'nl': (r'vandaag|vanmorgen|vanmiddag|vanavond',r'morgen',r'volgende week'),
    'ja': (r'今日|今朝|本日',r'明日|あした',r'来週'),
    'zh': (r'今天|今日|今早',r'明天|明日',r'下周|下星期'),
    'ar': (r'اليوم|صباح اليوم',r'غد(?:ا|ًا|اً)',r'الأسبوع (?:المقبل|القادم)'),
}


MATCHERS = {
    locale: tuple(re.compile(f'(?:{term})' if locale in ('ja','zh') else rf'(?<!\w)(?:{term})(?!\w)')
                  for term in phrases)
    for locale, phrases in PERIODS.items()
}


def time_references(text, language):
    value = unicodedata.normalize('NFC', text).lower().replace('i\u0307','i')
    matches = [(match.start(),match.end(),period)
               for period,regex in enumerate(MATCHERS.get(language,()))
               for match in regex.finditer(value)]
    return {period for lo,hi,period in matches
            if not any(other_lo<=lo and hi<=other_hi and other_hi-other_lo>hi-lo
                       for other_lo,other_hi,_ in matches)}


def temporal_views(text, questions, locale):
    """Keep unmarked and coupled sentences in every view."""
    language = locale.split('-',1)[0].lower()
    asked = [time_references(q['question'],language) for q in questions]
    if not any(len(scope)==1 for scope in asked):
        return [text]*len(questions)
    statements = [text[start:end] for start,end in sentence_spans(text)]
    regions = [(statement,time_references(statement,language)) for statement in statements]
    explicit = set().union(*(scope for _,scope in regions if len(scope)==1))
    if len(explicit)<2:
        return [text]*len(questions)
    return [' '.join(statement for statement,scope in regions if len(scope)!=1 or scope==target)
            if len(target)==1 and target<=explicit else text for target in asked]
