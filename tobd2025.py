"""Единый воспроизводимый конвейер ТОБД. Версия 2023–2025; старые файлы не меняет."""
from pathlib import Path
import hashlib, json, os, re, time, unicodedata, sqlite3, html, warnings, platform
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from collections import Counter
import xml.etree.ElementTree as ET
import numpy as np
import pandas as pd
import requests
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier
from sklearn.metrics import roc_auc_score, accuracy_score, precision_score, recall_score, f1_score
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

VERSION='2023_2025_v1'; SEED=42
START=pd.Timestamp('2023-01-01'); END=pd.Timestamp('2025-12-31'); TEST_START=pd.Timestamp('2025-01-01')
COMMIT='9d79b3a904969bcf426a374f519365a00d2a59a4'; BLOB='3c86117c914913fe38d4f055ea5275327661767c'
URL=f'https://raw.githubusercontent.com/Irene-Wu-1002/Spotify-Trend-Analyzer/{COMMIT}/data/processed/processed_chart_tracks_enriched_features.csv'
AUDIO=['tempo','energy','zero_crossing_rate','spectral_centroid','spectral_rolloff','mfcc_1','mfcc_2','chroma_mean','chroma_std']
RAW_COLS=['rank','uri','artist_names','track_name','source','peak_rank','previous_rank','weeks_on_chart','streams','date']+AUDIO+['artist_count','collaboration_type','monthly_listeners','popularity_score']
MB_COLS=['artist_key','artist_name','mbid','mb_name','mb_type','country','gender','alias_count','genre_count','tag_count','life_begin','life_end','fetched_at','match_method']
LB_COLS=['artist_key','artist_mbid','recording_mbid','artist_credit','recording_name','release_name','duration_ms','listen_count','user_count','fetched_at']
G_COLS=['artist_key','article_id','publication_date','title','web_url','author','artist_in_title','word_count','tag_count','mention_count','sentiment','decision','body_text']
TEXT=['article_count','mention_count','mean_word_count','mean_sentiment']
FEATURES=AUDIO+['credit_count']
TARGET_G=120; TARGET_MB=120; G_BUDGET=450; G_MAX_PAGES=25
MB_NS={'m':'http://musicbrainz.org/ns/mmd-2.0#'}
# Явное исключение: запятая внутри сценического имени, а не разделитель соавторов.
COMMA_NAMES=['Tyler, The Creator','Earth, Wind & Fire','Crosby, Stills, Nash & Young']

def root():
    p=Path.cwd().resolve()
    for q in (p,*p.parents):
        if (q/'tobd2025.py').is_file(): return q
    raise FileNotFoundError('Откройте корневую папку проекта с tobd2025.py.')

def paths(base=None):
    b=Path(base or root()); raw=b/'data/raw/spotify_charts_2021_2026.csv'; out=b/'data/processed_2023_2025'; cache=b/'.tobd-cache/2023_2025'
    for p in (raw.parent,out,cache): p.mkdir(parents=True,exist_ok=True)
    return raw,out,cache

def now(): return datetime.now(timezone.utc).isoformat()
def norm(x):
    if pd.isna(x): return ''
    value=unicodedata.normalize('NFKC',str(x)).casefold().strip()
    tokens=' '.join(re.findall(r'[^\W_]+',value,flags=re.UNICODE))
    return tokens or value  # Сценическое имя ¥$ не превращается в пустой ключ.
def credit_names(x):
    s=str(x).strip(); parts=[]
    while s:
        hit=next((name for name in COMMA_NAMES if s.casefold()==name.casefold() or s.casefold().startswith(name.casefold()+', ')),None)
        if hit:
            parts.append(s[:len(hit)]); s=s[len(hit):].removeprefix(', ')
        elif ', ' in s:
            name,s=s.split(', ',1); parts.append(name.strip())
        else: parts.append(s.strip()); break
    return parts

def first_artist(x):
    parts=credit_names(x); return parts[0] if parts else ''
def save(df,p):
    p=Path(p); tmp=p.with_suffix(p.suffix+'.tmp'); df.to_csv(tmp,index=False); tmp.replace(p)
def jwrite(obj,p):
    p=Path(p); tmp=p.with_suffix(p.suffix+'.tmp'); tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,default=str),encoding='utf-8'); tmp.replace(p)
def blob_hash(p):
    b=Path(p).read_bytes(); return hashlib.sha1(f'blob {len(b)}\0'.encode()+b).hexdigest()
def ensure_raw(base=None):
    raw,_,_=paths(base)
    if not raw.exists():
        print('Загрузка зафиксированного CSV Spotify…',flush=True)
        with requests.get(URL,timeout=(15,120),stream=True) as r:
            r.raise_for_status(); tmp=raw.with_suffix('.tmp')
            with tmp.open('wb') as f:
                for block in r.iter_content(65536): f.write(block)
            if blob_hash(tmp)!=BLOB: tmp.unlink(); raise ValueError('Контрольная сумма CSV не совпала с проверенной версией.')
            tmp.replace(raw)
    if blob_hash(raw)!=BLOB: raise ValueError(f'CSV не совпадает с проверенным Git blob {BLOB}. Не подменяйте данные. Скачайте URL из README.')
    return raw

def clean(raw,strict=True):
    missing=set(RAW_COLS)-set(raw.columns)
    if missing: raise ValueError(f'Отсутствуют столбцы: {missing}')
    d=raw[RAW_COLS].copy(); d['week']=pd.to_datetime(d.date,errors='coerce'); d=d.loc[d.week.between(START,END)].copy()
    for c in ['rank','streams','peak_rank','previous_rank','weeks_on_chart','artist_count','collaboration_type']+AUDIO: d[c]=pd.to_numeric(d[c],errors='coerce')
    d['track_id']=d.uri.astype(str).str.extract(r'^spotify:track:([A-Za-z0-9]+)$')[0]
    d['credit_count']=d.artist_names.map(lambda x:len(credit_names(x))); d['artist_name']=d.artist_names.map(first_artist); d['artist_key']=d.artist_name.map(norm); d['track_key']=d.track_name.map(norm)
    essential=['week','track_id','artist_names','track_name','streams','rank']; assert not d[essential].isna().any().any(), 'Пропуск обязательного признака'
    assert d.artist_key.ne('').all() and d.track_key.ne('').all() and d.streams.ge(0).all() and d['rank'].between(1,50).all()
    assert not d.duplicated(['track_id','week']).any() and not d.duplicated(['week','rank']).any(), 'Дубли в чарте'
    if strict:
        expected=pd.date_range('2023-01-05','2025-12-25',freq='W-THU'); assert len(d)==7800 and d.groupby('week').size().eq(50).all() and set(d.week)==set(expected), 'Неполный чарт'
    for c in AUDIO: d[c]=d[c].replace([np.inf,-np.inf],np.nan)
    d.loc[d.tempo.le(0),'tempo']=np.nan
    assert d.groupby('track_id').artist_key.nunique().max()==1, 'Нестабильный основной исполнитель'
    return d.sort_values(['week','rank']).reset_index(drop=True)

def quality(d):
    return pd.DataFrame({'dtype':d.dtypes.astype(str),'non_missing':d.notna().sum(),'missing':d.isna().sum(),'distinct':d.nunique(dropna=True)})
def artists(d):
    a=d.groupby('artist_key',as_index=False).agg(artist_name=('artist_name','first'),streams=('streams','sum'),chart_weeks=('week','nunique'),tracks=('track_id','nunique')).sort_values(['streams','artist_key'],ascending=[False,True]).reset_index(drop=True)
    a['quartile']=pd.qcut(a.streams.rank(method='first'),4,labels=[1,2,3,4]).astype(int) if len(a)>=4 else 1
    return a

def sample_artists(a,n):
    # 12 лидеров входят в план, остаток распределяется по квартилям без замены.
    n=min(n,len(a)); top=a.head(min(12,n)); rest=a.drop(top.index); parts=[top]; left=n-len(top)
    groups=list(rest.groupby('quartile',sort=True)); base,extra=divmod(left,max(1,len(groups)))
    for i,(_,g) in enumerate(groups): parts.append(g.sample(min(len(g),base+(i<extra)),random_state=SEED))
    p=pd.concat(parts); pool=a.drop(p.index)
    if len(p)<n: p=pd.concat([p,pool.sample(n-len(p),random_state=SEED)])
    # Чередование квартилей после топ-12 снижает смещение при остановке API.
    rest=p.drop(top.index).copy(); rest['_i']=rest.groupby('quartile').cumcount()
    return pd.concat([top,rest.sort_values(['_i','quartile']).drop(columns='_i')]).reset_index(drop=True)

class FetchError(Exception):
    def __init__(self,status,reason): self.status=status; self.reason=reason; super().__init__(reason)
# Сетевой режим: не более одного запроса одновременно; ограниченный повтор.
MB_INTERVAL = 3.0
RETRY_DELAYS = (15, 30, 60)
MAX_RETRY_AFTER = 120

def retry_after_seconds(header):
    if not header:
        return 0.0
    try:
        return max(0.0, float(int(header)))
    except (ValueError, TypeError):
        try:
            date = parsedate_to_datetime(header)
            if date.tzinfo is None:
                date = date.replace(tzinfo=timezone.utc)
            return max(0.0, (date-datetime.now(timezone.utc)).total_seconds())
        except (ValueError, TypeError, OverflowError):
            return 0.0

class Client:
    def __init__(self,base=None,online=False,online_services=None):
        self.online_services = frozenset(online_services) if online_services is not None else frozenset(('musicbrainz','listenbrainz','guardian'))
        if not self.online_services <= {'musicbrainz','listenbrainz','guardian'}:
            raise ValueError('Неизвестный источник в online_services')
        self.base=Path(base or root()); _,_,self.cache=paths(self.base); self.online=online; self.s=requests.Session(); self.last={}; self.stopped={}
        try:
            from dotenv import dotenv_values
            self.env={**dotenv_values(self.base/'.env'),**os.environ}
        except ImportError: self.env=dict(os.environ)
        self.db=sqlite3.connect(self.cache/'responses.sqlite'); self.db.execute('CREATE TABLE IF NOT EXISTS cache (key TEXT PRIMARY KEY, body TEXT, fetched TEXT)'); self.db.execute('CREATE TABLE IF NOT EXISTS calls (service TEXT, day TEXT)'); self.db.commit()
    def close(self): self.db.close(); self.s.close()
    def fetch(self,service,url,params=None):
        params=dict(params or {}); public={k:v for k,v in params.items() if k not in ('api-key','api_key')}; key=hashlib.sha256(json.dumps([service,url,public],sort_keys=True).encode()).hexdigest()
        hit=self.db.execute('SELECT body,fetched FROM cache WHERE key=?',(key,)).fetchone()
        # Совместимость с кэшем прежнего конвейера, но только идентичный URL и параметры.
        if not hit and service=='musicbrainz':
            old=self.base/'.tobd-cache/responses.sqlite'
            if old.is_file():
                try:
                    with sqlite3.connect(old) as db: hit=db.execute('SELECT body,fetched FROM cache WHERE key=?',(key,)).fetchone()
                except sqlite3.Error: pass
        def parse(body):
            if service=='musicbrainz':
                obj=ET.fromstring(body)
                if obj.tag!='{http://musicbrainz.org/ns/mmd-2.0#}metadata': raise ValueError('XML не MusicBrainz')
                return obj
            obj=json.loads(body)
            if service=='guardian' and (not isinstance(obj,dict) or obj.get('response',{}).get('status')!='ok'): raise ValueError('Некорректный JSON Guardian')
            if service=='listenbrainz' and not isinstance(obj,list): raise ValueError('Некорректный JSON ListenBrainz')
            return obj
        if hit:
            try: return parse(hit[0]),hit[1]
            except (ValueError,ET.ParseError,TypeError): pass
        # Дополнительный локальный кэш прямых запросов ListenBrainz из предыдущей диагностики.
        if service=='listenbrainz':
            old=self.base/'.tobd-cache/listenbrainz-top-recordings'/ (url.rsplit('/',1)[-1]+'.json')
            if old.is_file():
                try:
                    o=json.loads(old.read_text()); return parse(json.dumps(o['data'])),o['fetched_at']
                except (ValueError,KeyError,TypeError): pass
        if not self.online or service not in self.online_services: raise FetchError('cache_miss','Нет сохранённого ответа; сеть отключена для источника')
        if service in self.stopped: raise FetchError('stopped',self.stopped[service])
        if service=='guardian':
            token=self.env.get('GUARDIAN_API_KEY');
            if not token: self.stopped[service]='Не задан GUARDIAN_API_KEY'; raise FetchError('stopped',self.stopped[service])
            params['api-key']=token
        headers={'User-Agent':'TOBD-music-study/3.0'}
        if service=='musicbrainz':
            email=self.env.get('MUSICBRAINZ_EMAIL')
            if not email: self.stopped[service]='Не задан MUSICBRAINZ_EMAIL'; raise FetchError('stopped',self.stopped[service])
            headers['User-Agent']+=f' ({email})'
        for attempt in range(len(RETRY_DELAYS)+1 if service=='musicbrainz' else 2):
            day=now()[:10]
            if service=='guardian':
                used=self.db.execute('SELECT count(*) FROM calls WHERE service=? AND day=?',(service,day)).fetchone()[0]
                # Старый кэш учитывается в общем локальном бюджете, без чтения секретов.
                old=self.base/'.tobd-cache/responses.sqlite'
                if old.is_file():
                    try:
                        with sqlite3.connect(old) as c: used+=c.execute('SELECT count(*) FROM calls WHERE service=? AND day=?',(service,day)).fetchone()[0]
                    except sqlite3.Error: pass
                if used>=G_BUDGET: self.stopped[service]='Локальный дневной бюджет Guardian'; raise FetchError('stopped',self.stopped[service])
            interval=MB_INTERVAL if service=='musicbrainz' else 1.2
            wait=interval-(time.monotonic()-self.last.get(service,-1e9));
            if wait>0: time.sleep(wait)
            self.last[service]=time.monotonic(); self.db.execute('INSERT INTO calls VALUES (?,?)',(service,day)); self.db.commit()
            try: r=self.s.get(url,params=params,headers=headers,timeout=(12,35),allow_redirects=False)
            except requests.RequestException as e:
                if service=='musicbrainz' and attempt < len(RETRY_DELAYS):
                    pause=RETRY_DELAYS[attempt]
                    print(f'MusicBrainz: {type(e).__name__}; повтор через {pause} с.',flush=True)
                    time.sleep(pause); continue
                if service!='musicbrainz' and attempt==0: time.sleep(2); continue
                self.stopped[service]=type(e).__name__; raise FetchError('stopped',self.stopped[service])
            if r.status_code==200:
                try: o=parse(r.text)
                except (ValueError,ET.ParseError,TypeError): raise FetchError('invalid_response','Не удалось разобрать ответ')
                stamp=now(); self.db.execute('INSERT OR REPLACE INTO cache VALUES (?,?,?)',(key,r.text,stamp)); self.db.commit(); return o,stamp
            if service=='musicbrainz' and r.status_code in (429,503):
                requested=retry_after_seconds(r.headers.get('Retry-After'))
                if attempt < len(RETRY_DELAYS) and requested <= MAX_RETRY_AFTER:
                    pause=max(RETRY_DELAYS[attempt],requested)
                    print(f'MusicBrainz: HTTP {r.status_code}; повтор {attempt+1}/{len(RETRY_DELAYS)} через {pause:.0f} с.',flush=True)
                    time.sleep(pause); continue
                self.stopped[service]=f'HTTP {r.status_code}; повторные попытки исчерпаны или сервер запросил длительную паузу'
                print(f'MusicBrainz: {self.stopped[service]}. Дальше только кэш.',flush=True)
                raise FetchError('stopped',self.stopped[service])
            if service!='musicbrainz' and r.status_code==503 and attempt==0 and not r.headers.get('Retry-After'): time.sleep(3); continue
            if r.status_code in (429,503) or (r.status_code in (401,403) and service!='listenbrainz'):
                self.stopped[service]=f'HTTP {r.status_code}'; raise FetchError('stopped',self.stopped[service])
            raise FetchError(f'http_{r.status_code}',f'HTTP {r.status_code}')
        raise FetchError('error','Запрос не выполнен')

def prior_mb(base):
    # Предыдущие XML-данные: повторное использование по точному имени, только однозначный MBID.
    candidates=[Path(base)/'data/processed_v2/listenbrainz/partial/musicbrainz_artists.csv',Path(base)/'data/processed_v2/listenbrainz/musicbrainz_artists.csv',Path(base)/'data/processed_v2/musicbrainz_artists.csv']
    rows=[]
    for p in candidates:
        if p.is_file():
            x=pd.read_csv(p); need={'mbid','mb_name','alias_count','genre_count','tag_count'}
            if need<=set(x): rows.append(x)
    if not rows:return {}
    d=pd.concat(rows,ignore_index=True); d['key']=d.mb_name.map(norm); out={}
    for k,g in d.dropna(subset=['mbid']).groupby('key'):
        if k and g.mbid.nunique()==1: out[k]=g.iloc[0].to_dict()
    return out

def collect_mb(plan,client):
    old=prior_mb(client.base); records=[]; statuses=[]; url='https://musicbrainz.org/ws/2/artist/'
    for i,a in enumerate(plan.itertuples(index=False),1):
        try:
            row=old.get(a.artist_key)
            if row:
                rec={c:row.get(c,np.nan) for c in MB_COLS}; rec.update(artist_key=a.artist_key,artist_name=a.artist_name,fetched_at=row.get('mb_fetched_at'),match_method='prior_exact_name')
            else:
                escaped=re.sub(r'([+\-!(){}\[\]^"~*?:\\/])',r'\\\1',a.artist_name)
                doc,_=client.fetch('musicbrainz',url,{'query':f'artist:"{escaped}"','limit':25}); listing=doc.find('m:artist-list',MB_NS)
                if listing is None: raise FetchError('invalid_response','Нет списка XML')
                exact=[]
                for ar in listing.findall('m:artist',MB_NS):
                    names=[ar.findtext('m:name',default='',namespaces=MB_NS)]+[v.text or '' for v in ar.findall('m:alias-list/m:alias',MB_NS)]
                    if a.artist_key in set(map(norm,names)): exact.append(ar.get('id'))
                exact=list(set(filter(None,exact)))
                if len(exact)!=1 or int(listing.get('count',len(listing)))>len(listing): raise FetchError('ambiguous' if exact else 'not_found','Нет однозначного полного совпадения имени')
                mid=exact[0]; doc,stamp=client.fetch('musicbrainz',url+mid,{'inc':'aliases+genres+tags+ratings'}); ar=doc.find('m:artist',MB_NS)
                if ar is None or ar.get('id')!=mid: raise FetchError('invalid_response','MBID не совпадает')
                val=lambda name:ar.findtext('m:'+name,default='',namespaces=MB_NS)
                rec=dict(artist_key=a.artist_key,artist_name=a.artist_name,mbid=mid,mb_name=val('name'),mb_type=ar.get('type',''),country=val('country'),gender=val('gender'),alias_count=len(ar.findall('m:alias-list/m:alias',MB_NS)),genre_count=len(ar.findall('m:genre-list/m:genre',MB_NS)),tag_count=len(ar.findall('m:tag-list/m:tag',MB_NS)),life_begin=ar.findtext('m:life-span/m:begin',default='',namespaces=MB_NS),life_end=ar.findtext('m:life-span/m:end',default='',namespaces=MB_NS),fetched_at=stamp,match_method='unique_exact_name')
            records.append(rec); status,reason='matched',''
        except FetchError as e: status,reason=e.status,e.reason
        statuses.append(dict(artist_key=a.artist_key,status=status,reason=reason))
        print(f'MusicBrainz {i}/{len(plan)}: {a.artist_name} — {status}; найдено {len(records)}',flush=True)
    df=pd.DataFrame(records,columns=MB_COLS); log=pd.DataFrame(statuses,columns=['artist_key','status','reason']); conflict=df.mbid.duplicated(keep=False); log.loc[log.artist_key.isin(df.loc[conflict,'artist_key']),'status']='id_conflict'; return df.loc[~conflict].reset_index(drop=True),log

def collect_lb(mb,client):
    rows=[]; logs=[]
    for i,a in enumerate(mb.itertuples(index=False),1):
        try:
            data,stamp=client.fetch('listenbrainz','https://api.listenbrainz.org/1/popularity/top-recordings-for-artist/'+a.mbid); count=0
            for t in data:
                if not isinstance(t,dict) or a.mbid not in (t.get('artist_mbids') or []) or not t.get('recording_mbid'): continue
                rows.append(dict(artist_key=a.artist_key,artist_mbid=a.mbid,recording_mbid=t['recording_mbid'],artist_credit=t.get('artist_name'),recording_name=t.get('recording_name'),release_name=t.get('release_name'),duration_ms=t.get('length'),listen_count=t.get('total_listen_count'),user_count=t.get('total_user_count'),fetched_at=stamp));count+=1
            status,reason=('matched' if count else 'empty'),''
        except FetchError as e: status,reason=e.status,e.reason; count=0
        logs.append(dict(artist_key=a.artist_key,status=status,reason=reason,records=count))
        print(f'ListenBrainz {i}/{len(mb)}: {a.artist_name} — {status}; записей {count}',flush=True)
    d=pd.DataFrame(rows,columns=LB_COLS).drop_duplicates(['artist_mbid','recording_mbid']);
    for c in ['duration_ms','listen_count','user_count']: d[c]=pd.to_numeric(d[c],errors='coerce'); d.loc[d[c]<0,c]=np.nan
    return d,pd.DataFrame(logs,columns=['artist_key','status','reason','records'])

def collect_guardian(plan,client):
    try:
        from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
        analyzer=SentimentIntensityAnalyzer()
    except ImportError: analyzer=None
    rows=[]; logs=[]
    for i,a in enumerate(plan.itertuples(index=False),1):
        found={}; pages=0; expected=None; seen=set(); status='complete'; reason=''; name=a.artist_name; needle=a.artist_key
        if not re.search(r'[^\W_]',needle):
            logs.append(dict(artist_key=needle,status='unsupported_name',reason='Символьное имя: нет надёжного текстового правила',pages=0,accepted=0,excluded=0)); print(f'Guardian {i}/{len(plan)}: {name} — unsupported_name',flush=True); continue
        pattern=re.compile(r'(?<!\w)'+re.escape(needle)+r'(?!\w)')
        for page in range(1,G_MAX_PAGES+1):
            try:
                obj,_=client.fetch('guardian','https://content.guardianapis.com/search',{'q':'"'+name.replace('"','')+'"','section':'music','from-date':str(START.date()),'to-date':str(END.date()),'page-size':50,'page':page,'order-by':'oldest','show-fields':'headline,byline,bodyText,wordcount','show-tags':'keyword'})
                resp=obj['response']; pagination=(int(resp['pages']),int(resp['total'])); items=resp['results']
                if expected is None: expected=pagination
                ids=[x['id'] for x in items]
                if resp['currentPage']!=page or expected!=pagination or len(ids)!=len(set(ids)) or seen.intersection(ids): raise FetchError('partial','Нестабильная пагинация')
                seen.update(ids); pages+=1
                for item in items:
                    date=pd.to_datetime(item.get('webPublicationDate'),utc=True,errors='coerce');
                    if pd.isna(date) or not START<=date.tz_convert(None).normalize()<=END or item.get('sectionId')!='music': continue
                    f=item.get('fields') or {}; body=' '.join(html.unescape(re.sub(r'<[^>]+>',' ',str(f.get('bodyText') or ''))).split()); title=item.get('webTitle',''); tags=item.get('tags') or []; matches=list(pattern.finditer(norm(body))); in_title=bool(pattern.search(norm(title))); tag_exact=any(norm(t.get('webTitle',''))==needle for t in tags)
                    # Консервативный операциональный критерий: сомнительные пары исключаются, а не объявляются проверенными вручную.
                    accepted=bool(body and matches and (tag_exact or (' ' in needle and in_title)))
                    decision='accept' if accepted else 'excluded_uncertain'
                    found[item['id']]=dict(artist_key=needle,article_id=item['id'],publication_date=date,title=title,web_url=item.get('webUrl',''),author=f.get('byline',''),artist_in_title=in_title,word_count=len(body.split()),tag_count=len(tags),mention_count=len(matches),sentiment=analyzer.polarity_scores(body)['compound'] if accepted and analyzer else np.nan,decision=decision,body_text=body if accepted else '')
                if page>=max(1,pagination[0]):
                    if len(seen)!=pagination[1]: raise FetchError('partial','Получены не все результаты')
                    break
            except FetchError as e: status=e.status; reason=e.reason; break
            except (KeyError,ValueError,TypeError): status='partial';reason='Некорректная структура страницы';break
        else: status='page_limit';reason='Достигнут лимит страниц'
        rows.extend(found.values()); logs.append(dict(artist_key=needle,status=status,reason=reason,pages=pages,accepted=sum(r['decision']=='accept' for r in found.values()),excluded=sum(r['decision']!='accept' for r in found.values())))
        print(f'Guardian {i}/{len(plan)}: {name} — {status}; страниц {pages}; принято {logs[-1]["accepted"]}',flush=True)
    return pd.DataFrame(rows,columns=G_COLS),pd.DataFrame(logs,columns=['artist_key','status','reason','pages','accepted','excluded'])

def weekly_text(d,g,log):
    complete=set(log.loc[log.status.eq('complete'),'artist_key']); accepted=g.loc[g.decision.eq('accept')].copy(); accepted['day']=pd.to_datetime(accepted.publication_date,utc=True).dt.tz_convert(None).dt.normalize(); groups={k:v.sort_values('day') for k,v in accepted.groupby('artist_key')}; rows=[]
    for a in d[['artist_key','week']].drop_duplicates().itertuples(index=False):
        # Дата чарта принята за конец недели; исключаем последние 7 дней с запасом.
        cutoff=a.week-pd.Timedelta(days=7); begin=cutoff-pd.Timedelta(days=28); covered=a.artist_key in complete and begin>=START
        row=dict(artist_key=a.artist_key,week=a.week,guardian_covered=covered,article_count=np.nan,mention_count=np.nan,mean_word_count=np.nan,mean_sentiment=np.nan)
        if covered:
            v=groups.get(a.artist_key,accepted.iloc[:0]); v=v.loc[v.day.ge(begin)&v.day.lt(cutoff)]
            row.update(article_count=v.article_id.nunique(),mention_count=v.mention_count.sum(),mean_word_count=v.word_count.mean(),mean_sentiment=v.sentiment.mean())
        rows.append(row)
    return pd.DataFrame(rows)

def monthly(d):
    x=d.assign(month=d.week.dt.to_period('M').astype(str)); w=x.groupby('month').week.nunique().rename('calendar_chart_weeks'); m=x.groupby(['artist_key','month'],as_index=False).agg(artist_name=('artist_name','first'),chart_streams=('streams','sum'),chart_weeks=('week','nunique'),tracks=('track_id','nunique'),mean_rank=('rank','mean')).merge(w,on='month',validate='m:1'); m['weekly_mean']=m.chart_streams/m.calendar_chart_weeks; m=m.sort_values(['artist_key','month']).reset_index(drop=True); p=m.groupby('artist_key').weekly_mean.shift(); prev=m.groupby('artist_key').month.shift(); adjacent=pd.PeriodIndex(m.month,freq='M').asi8-pd.PeriodIndex(prev,freq='M').asi8==1; m['growth_pct']=np.where(adjacent & p.gt(0),(m.weekly_mean/p-1)*100,np.nan);return m

def build(d,mb,lb,g,glog):
    text=weekly_text(d,g,glog); merged=d.merge(mb.drop(columns='artist_name'),on='artist_key',how='left',validate='m:1').merge(text,on=['artist_key','week'],how='left',validate='m:1'); assert len(merged)==len(d) and merged.streams.sum()==d.streams.sum() and not merged.duplicated(['track_id','week']).any(); return merged,monthly(d)

def assemble(base=None,online=False,online_services=None):
    base=Path(base or root()); raw,out,cache=paths(base); d=clean(pd.read_csv(ensure_raw(base))); a=artists(d); plan=sample_artists(a,TARGET_MB); gplan=sample_artists(a,TARGET_G); c=Client(base,online,online_services)
    print('Сбор 2.3. Сетевые источники:', ', '.join(sorted(c.online_services)) if online else 'нет',flush=True)
    try:
        mb,mlog=collect_mb(plan,c)
        lb,llog=collect_lb(mb,c)
        g,glog=collect_guardian(gplan,c)
    finally: c.close()
    # Не сохраняем тексты и полный список отклонённых заголовков в публичной витрине.
    corpus=g.loc[g.decision.eq('accept')].drop_duplicates('article_id').sort_values('article_id'); tfidf_shape=None
    if len(corpus):
        from scipy import sparse
        try:
            vec=TfidfVectorizer(stop_words='english',max_features=1000,min_df=1 if len(corpus)<10 else 2,ngram_range=(1,2)); mat=vec.fit_transform(corpus.body_text); tfidf_shape=list(mat.shape); sparse.save_npz(cache/'tfidf.npz',mat); jwrite(vec.get_feature_names_out().tolist(),cache/'tfidf_vocabulary.json'); save(corpus[['article_id','publication_date']],cache/'tfidf_rows.csv')
        except ValueError: pass
    merged,month=build(d,mb,lb,g,glog); accepted=g.loc[g.decision.eq('accept')].drop(columns='body_text');
    audit=g.drop(columns='body_text'); parts=[]
    for _,group in audit.sort_values(['artist_key','article_id']).groupby('decision'):
        parts.append(group.sample(min(20,len(group)),random_state=SEED))
    review=pd.concat(parts,ignore_index=True) if parts else audit.iloc[:0].copy()
    review['manual_decision']=''; review['manual_comment']=''; save(review,out/'guardian_review_sample.csv')
    for name,frame in {'spotify_clean':d,'artist_plan':plan,'guardian_plan':gplan,'musicbrainz_artists':mb,'musicbrainz_status':mlog,'listenbrainz_recordings':lb,'listenbrainz_status':llog,'guardian_metadata':accepted,'guardian_status':glog,'guardian_audit':g.drop(columns='body_text'),'track_week':merged,'artist_month':month}.items():save(frame,out/(name+'.csv'))
    manifest=dict(version=VERSION,created_at=now(),source_commit=COMMIT,source_blob=blob_hash(raw),period_start=str(START.date()),period_end=str(END.date()),spotify_rows=len(d),spotify_tracks=d.track_id.nunique(),spotify_artists=d.artist_key.nunique(),musicbrainz_plan=len(plan),musicbrainz_matched=len(mb),listenbrainz_artists=lb.artist_key.nunique(),listenbrainz_records=len(lb),listenbrainz_unique_recordings=lb.recording_mbid.nunique(),guardian_plan=len(gplan),guardian_complete=int(glog.status.eq('complete').sum()),guardian_unique_articles=corpus.article_id.nunique(),guardian_excluded=int(g.decision.ne('accept').sum()),guardian_covered_rows=int(merged.guardian_covered.sum()),guardian_positive_rows=int(merged.article_count.gt(0).sum()),tfidf_shape=tfidf_shape,network_enabled=online,network_services=sorted(c.online_services) if online else [],collector_revision='retry_progress_v2',status_counts={k:v.status.value_counts().to_dict() for k,v in [('musicbrainz',mlog),('listenbrainz',llog),('guardian',glog)]},limitations='Не все записи обязаны сопоставиться; статусы и покрытия отражают фактические ответы.')
    manifest['table_sha256']={name:hashlib.sha256((out/(name+'.csv')).read_bytes()).hexdigest() for name in ['spotify_clean','artist_plan','guardian_plan','musicbrainz_artists','musicbrainz_status','listenbrainz_recordings','listenbrainz_status','guardian_metadata','guardian_status','guardian_audit','track_week','artist_month']}
    jwrite(manifest,out/'manifest.json');return manifest

def load_marts(base=None):
    raw,out,_=paths(base)
    if not (out/'manifest.json').is_file(): raise FileNotFoundError('Сначала выполните 2.3: отсутствует манифест новой версии.')
    m=json.loads((out/'manifest.json').read_text()); assert m['version']==VERSION and m['source_blob']==BLOB and blob_hash(raw)==BLOB, 'Неверная версия или исходный CSV'
    for name,digest in m['table_sha256'].items():
        assert hashlib.sha256((out/(name+'.csv')).read_bytes()).hexdigest()==digest, f'Таблица {name} изменилась: повторите 2.3'
    d=pd.read_csv(out/'track_week.csv',parse_dates=['week']); a=pd.read_csv(out/'artist_month.csv'); assert len(d)==m['spotify_rows']==7800 and not d.duplicated(['track_id','week']).any(); return d,a,m

def business(d,m):
    a=artists(d); top=a.head(10); g=m.copy(); g['rise']=g.growth_pct.gt(0); g['streak']=g.groupby('artist_key').rise.transform(lambda x:x.groupby((~x).cumsum()).cumsum()); rising=g.groupby('artist_key',as_index=False).agg(max_streak=('streak','max'),max_growth_pct=('growth_pct','max')); rising=rising.merge(a[['artist_key','artist_name']],on='artist_key'); seq=rising.loc[rising.max_streak.ge(2)].sort_values(['max_streak','max_growth_pct'],ascending=False); growth=g.loc[g.growth_pct.ge(10)].sort_values('growth_pct',ascending=False); joint=a.loc[a.streams.ge(a.streams.quantile(.75))&a.chart_weeks.ge(a.chart_weeks.quantile(.75))].sort_values('streams',ascending=False); return top,seq,growth,joint

def model_set():
    return {'Dummy':DummyClassifier(strategy='prior',random_state=SEED),'Logistic Regression':make_pipeline(SimpleImputer(strategy='median'),StandardScaler(),LogisticRegression(max_iter=2000,class_weight='balanced',random_state=SEED)), 'Random Forest':make_pipeline(SimpleImputer(strategy='median'),RandomForestClassifier(n_estimators=150,max_depth=10,min_samples_leaf=5,class_weight='balanced',random_state=SEED,n_jobs=1))}
def split(d):
    train=d.week.lt(TEST_START); test=~train; threshold=d.loc[train,'streams'].quantile(.75); y=d.streams.ge(threshold).astype(int); return train,test,y,float(threshold)
def scores(model,x,y):
    p=model.predict(x); prob=model.predict_proba(x)[:,1];return dict(roc_auc=roc_auc_score(y,prob) if y.nunique()==2 else np.nan,accuracy=accuracy_score(y,p),precision=precision_score(y,p,zero_division=0),recall=recall_score(y,p,zero_division=0),f1=f1_score(y,p,zero_division=0))
def ml(d):
    tr,te,y,threshold=split(d); rows=[]; models={}
    if y[tr].nunique()!=2 or y[te].nunique()!=2: raise ValueError('Для ML нужны оба класса в train и test')
    for name,model in model_set().items(): model.fit(d.loc[tr,FEATURES],y[tr]); rows.append(dict(model=name,**scores(model,d.loc[te,FEATURES],y[te]))); models[name]=model
    return pd.DataFrame(rows),models,threshold

def text_experiment(d):
    tr,te,y,threshold=split(d); covered=d.guardian_covered.astype(str).str.lower().eq('true'); positive=d.article_count.gt(0); cols=TEXT.copy();
    if d.loc[tr&covered,'mean_sentiment'].notna().sum()==0: cols.remove('mean_sentiment')
    # Нет принятых статей = 0 count/mentions; средние неизвестны, заполняет только train-imputer.
    t=tr&covered; e=te&covered; report={'train_rows':int(t.sum()),'test_rows':int(e.sum()),'train_positive':int((t&positive).sum()),'test_positive':int((e&positive).sum()),'train_artists':d.loc[t,'artist_key'].nunique(),'test_artists':d.loc[e,'artist_key'].nunique()}
    # Предварительные, фиксированные пороги достаточности; это не расчёт мощности.
    ok=t.sum()>=100 and e.sum()>=100 and (t&positive).sum()>=20 and (e&positive).sum()>=20 and report['train_artists']>=10 and report['test_artists']>=10 and y[t].nunique()==2 and y[e].nunique()==2
    if not ok:return pd.DataFrame(columns=['model','roc_auc','accuracy','precision','recall','f1']),{**report,'status':'insufficient_coverage'}
    rows=[]
    for name,features in [('Audio only',FEATURES),('Audio + Guardian',FEATURES+cols)]:
        model=model_set()['Logistic Regression']; model.fit(d.loc[t,features],y[t]);rows.append(dict(model=name,**scores(model,d.loc[e,features],y[e])))
    return pd.DataFrame(rows),{**report,'status':'evaluated'}

def lb_comparison(d,lb):
    # Сравнение на уровне исполнителя, медиана по доступным записям, не сумма каталогов.
    if lb.empty:return pd.DataFrame(columns=['artist_key','artist_name','streams','chart_weeks','lb_recordings','median_listens','median_users'])
    agg=lb.groupby('artist_key',as_index=False).agg(lb_recordings=('recording_mbid','nunique'),median_listens=('listen_count','median'),median_users=('user_count','median')); return artists(d).merge(agg,on='artist_key',validate='1:1')

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(); p.add_argument('--online',action='store_true'); args=p.parse_args(); print(json.dumps(assemble(online=args.online),ensure_ascii=False,indent=2))
