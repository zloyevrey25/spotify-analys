"""2.6 — автономный HTML-дашборд на сохранённых результатах ТОБД. Python 3.9+."""
from pathlib import Path
import hashlib
import json
import pandas as pd
import numpy as np


def _read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def _csv(out, name, columns):
    p = out / (name + '.csv')
    if not p.is_file():
        raise FileNotFoundError(f'Нет {p.name}. Выполните окончательные 2.4 и 2.5.')
    d = pd.read_csv(p)
    missing = set(columns) - set(d.columns)
    if missing:
        raise ValueError(f'{p.name}: отсутствуют поля {sorted(missing)}')
    return d


def _records(df, columns):
    # pandas JSON конвертирует NaN/NaT в null; никаких искусственных нулей.
    return json.loads(df.loc[:, columns].to_json(orient='records', force_ascii=False, date_format='iso', double_precision=12))


def _sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def collect_payload(d, month, manifest, out, t):
    """Только локальные данные. Не обращается к API, не обучает модели."""
    out = Path(out)
    analysis = _read_json(out / 'analysis_summary.json')
    perf = _read_json(out / 'performance_summary.json')
    if analysis.get('input_table_sha256') != manifest['table_sha256'] or perf.get('input_table_sha256') != manifest['table_sha256']:
        raise ValueError('2.4/2.5 рассчитаны на другом снимке. Повторите их на текущих витринах.')
    if perf.get('analysis_summary_sha256') != _sha(out / 'analysis_summary.json') or perf.get('metric_checks') != 'passed':
        raise ValueError('2.5 не согласован с окончательным 2.4. Повторите 2.5.')
    cols = ['artist_key', 'artist_name', 'track_id', 'track_name', 'week', 'streams', 'guardian_covered', 'article_count', 'mean_sentiment', 'mbid', 'country', 'mb_type']
    missing = set(cols) - set(d.columns)
    if missing:
        raise ValueError(f'В track_week отсутствуют поля {sorted(missing)}')
    assert len(d) == manifest['spotify_rows'] and not d.duplicated(['track_id','week']).any()
    assert int(d.streams.sum()) == int(month.chart_streams.sum())
    assert not month.duplicated(['artist_key','month']).any()
    a = t.artists(d)
    top, seq, growth, joint = t.business(d, month)
    cr = _csv(out, 'business_criteria', ['criterion','actual','minimum','met'])
    expected = dict(B1=len(top), B2=len(seq), B3=growth.artist_key.nunique(), B4=len(joint))
    for key, n in expected.items():
        if int(cr.loc[cr.criterion.eq(key),'actual'].iloc[0]) != n:
            raise ValueError(f'Несогласованные бизнес-критерии: {key}')
    if analysis['business_growth_events'] != len(growth) or analysis['business_growth_artists'] != growth.artist_key.nunique():
        raise ValueError('2.4: несогласованная динамика роста.')
    cor = _csv(out,'spearman_correlations',['feature','train_rho','test_rho'])
    ml = _csv(out,'ml_metrics',['model','roc_auc','f1','accuracy','precision','recall'])
    unseen = _csv(out,'ml_unseen_metrics',['model','roc_auc','f1','accuracy','precision','recall'])
    text = _csv(out,'text_metrics',['model','roc_auc','f1','accuracy','precision','recall'])
    sensitivity = _csv(out,'text_sensitivity',['subset','rows','artists','auc_audio','auc_text','delta_auc','f1_audio','f1_text'])
    bootstrap = _read_json(out/'text_bootstrap.json')
    if int(cor.train_rho.abs().ge(.10).sum()) != analysis['e1'] or not np.isclose(ml.loc[ml.model.ne('Dummy'),'roc_auc'].max(),analysis['best_auc']):
        raise ValueError('Таблицы корреляций или моделей не соответствуют 2.4.')
    if len(text)==2 and not np.isclose(text.roc_auc.iloc[1]-text.roc_auc.iloc[0],analysis['text_delta']):
        raise ValueError('Несогласованный текстовый эксперимент.')
    clusters = _csv(out,'track_clusters',['track_id','cluster','mean_streams']+list(t.AUDIO))
    sil = _csv(out,'cluster_silhouette',['k','silhouette'])
    profiles = _csv(out,'cluster_profiles_standardized',['cluster']+list(t.AUDIO))
    if clusters.track_id.duplicated().any() or set(clusters.track_id) != set(d.track_id):
        raise ValueError('Кластеры должны охватывать уникальные треки текущего снимка.')
    if len(sil)==0 or clusters.cluster.nunique()!=int(sil.loc[sil.silhouette.idxmax(),'k']):
        raise ValueError('Кластеры не соответствуют выбору k из 2.4.')
    lb = _csv(out,'listenbrainz_comparison',['artist_key','artist_name','streams','chart_weeks','lb_recordings','median_listens','median_users'])
    b = _csv(out,'performance',['stage','method','median_s','min_s','max_s'])
    bc = _csv(out,'performance_comparisons',['baseline','alternative','baseline_ms','alternative_ms','speedup','reduction_pct','ranges_overlap'])
    qt = _csv(out,'performance_ml_time_quality',['model','roc_auc','f1','fit_ms','predict_ms'])
    if len(b)!=perf['measurements'] or not b.median_s.gt(0).all():
        raise ValueError('Несогласованные замеры 2.5.')
    cross = ml[['model','roc_auc','f1']].merge(qt[['model','roc_auc','f1']],on='model',suffixes=('_analysis','_perf'),validate='1:1')
    if len(cross)!=len(ml) or not np.allclose(cross[['roc_auc_analysis','f1_analysis']],cross[['roc_auc_perf','f1_perf']],equal_nan=True):
        raise ValueError('Метрики 2.5 не соответствуют 2.4.')
    meta = d[['artist_key','artist_name','mbid','country','mb_type']].drop_duplicates('artist_key').copy()
    meta['mb_matched'] = meta.mbid.notna()
    meta = meta.drop(columns='mbid').merge(a[['artist_key','quartile']],on='artist_key',validate='1:1')
    w = d[['artist_key','track_id','week','streams','guardian_covered','article_count','mean_sentiment']].copy()
    w['week'] = w.week.dt.strftime('%Y-%m-%d')
    w['guardian_covered'] = w.guardian_covered.astype(str).str.lower().eq('true')
    # Тексты, API-ключи, сырые ответы, URL и внутренние пути не попадают в HTML.
    names = d[['track_id','track_name']].drop_duplicates('track_id')
    clusters = clusters.merge(names,on='track_id',validate='1:1')
    report = analysis.get('text_report',{})
    tr,te,y,threshold=t.split(d)
    common = lb[['streams','chart_weeks','median_listens','median_users']].dropna()
    rho = float(common.corr(method='spearman').loc['streams','median_listens']) if len(common)>=10 else None
    if rho is not None and not np.isfinite(rho): rho=None
    # Только необходимые поля манифеста: исключаем пути, служебные поля и ключи.
    keys=['created_at','period_start','period_end','spotify_rows','spotify_tracks','spotify_artists','musicbrainz_plan','musicbrainz_matched','listenbrainz_artists','listenbrainz_records','guardian_plan','guardian_complete','guardian_unique_articles','guardian_covered_rows','guardian_positive_rows']
    payload = {
        'snapshot':{k:manifest.get(k) for k in keys},
        'rows':_records(w,list(w.columns)), 'artists':_records(meta,list(meta.columns)),
        'tracks':_records(clusters,['track_id','track_name','cluster','mean_streams']+list(t.AUDIO)),
        'features':list(t.AUDIO), 'calendar':sorted(w.week.unique().tolist()),
        'business':_records(cr,['criterion','actual','minimum','met']),
        'growth_events':int(len(growth)), 'b4_streams':float(a.streams.quantile(.75)), 'b4_weeks':float(a.chart_weeks.quantile(.75)),
        'analysis':{k:analysis.get(k) for k in ['e1','best_auc','dummy_auc','h1','text_delta']},
        'train_n':int(tr.sum()),'test_n':int(te.sum()),'threshold':threshold,
        'unseen_n':int((te & ~d.track_id.isin(d.loc[tr,'track_id'])).sum()),
        'text_report':{k:report.get(k) for k in ['status','train_rows','test_rows','train_positive','test_positive','train_artists','test_artists']},
        'bootstrap':{k:bootstrap.get(k) for k in ['status','valid_replicates','lower95','upper95']},
        'correlations':_records(cor,['feature','train_rho','test_rho']),
        'ml':_records(ml,['model','roc_auc','f1','accuracy','precision','recall']),
        'unseen':_records(unseen,['model','roc_auc','f1','accuracy','precision','recall']),
        'text':_records(text,['model','roc_auc','f1','accuracy','precision','recall']),
        'sensitivity':_records(sensitivity,list(sensitivity.columns)),
        'silhouette':_records(sil,['k','silhouette']),
        'profiles':_records(profiles,['cluster']+list(t.AUDIO)),
        'lb':_records(lb,['artist_key','artist_name','streams','chart_weeks','lb_recordings','median_listens','median_users']),
        'lb_rho':rho,'lb_n':int(len(common)),
        'performance':_records(b,['stage','method','median_s','min_s','max_s']),
        'comparisons':_records(bc,['baseline','alternative','baseline_ms','alternative_ms','speedup','reduction_pct','ranges_overlap']),
        'quality_time':_records(qt,['model','roc_auc','f1','fit_ms','predict_ms']),
        'perf_summary':{k:perf.get(k) for k in ['measurements','repeats','critical_path_s','sum_medians_s','sequential_s']}
    }
    return payload


def write_dashboard(payload, target):
    from plotly.offline import get_plotlyjs
    template = (Path(__file__).resolve().parent/'tobd_dashboard_template.html').read_text(encoding='utf-8')
    data = json.dumps(payload,ensure_ascii=False,allow_nan=False,separators=(',',':')).replace('<','\\u003c').replace('>','\\u003e').replace('&','\\u0026').replace('\u2028','\\u2028').replace('\u2029','\\u2029')
    # Вставка JS и JSON в отдельные script-теги, без CDN.
    if '</script' in get_plotlyjs().lower():
        raise ValueError('Встроенный Plotly содержит закрывающий script-тег.')
    text = template.replace('/*__PLOTLY_JS__*/',get_plotlyjs(),1).replace('__PAYLOAD_JSON__',data,1)
    target=Path(target); target.parent.mkdir(parents=True,exist_ok=True)
    tmp=target.with_suffix('.html.tmp'); tmp.write_text(text,encoding='utf-8'); tmp.replace(target)
    return target


def build_dashboard():
    import tobd2025 as t
    raw,out,cache=t.paths()
    d,month,manifest=t.load_marts()
    payload=collect_payload(d,month,manifest,out,t)
    path=write_dashboard(payload,out/'dashboard_2023_2025.html')
    return path,payload


if __name__=='__main__':
    path,payload=build_dashboard()
    print(f'Готово: {path}\n{len(payload["rows"])} наблюдений; {len(payload["artists"])} исполнителей; {len(payload["tracks"])} треков.')
