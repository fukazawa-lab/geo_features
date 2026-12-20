"""Teaching utilities for JIS 1 km classification and event-count regression."""
from pathlib import Path
import io
import zipfile
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Patch
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, ConfusionMatrixDisplay,
    mean_absolute_error, mean_squared_error, r2_score)

PREFECTURES='北海道 青森県 岩手県 宮城県 秋田県 山形県 福島県 茨城県 栃木県 群馬県 埼玉県 千葉県 東京都 神奈川県 新潟県 富山県 石川県 福井県 山梨県 長野県 岐阜県 静岡県 愛知県 三重県 滋賀県 京都府 大阪府 兵庫県 奈良県 和歌山県 鳥取県 島根県 岡山県 広島県 山口県 徳島県 香川県 愛媛県 高知県 福岡県 佐賀県 長崎県 熊本県 大分県 宮崎県 鹿児島県 沖縄県'.split()
CODES={v:f'{i:02d}' for i,v in enumerate(PREFECTURES,1)}
COLORS=['#ffffcc','#feca65','#fc8c3b','#ec2d21','#800026']
LEVELS=['Low','Possible','Moderately high','High','Very high']

def read_csv(path, **kwargs):
    for enc in ('utf-8-sig','cp932'):
        try: return pd.read_csv(path,encoding=enc,**kwargs)
        except UnicodeDecodeError: pass
    raise ValueError('Unknown CSV encoding')

def load_database(path):
    d=pd.read_parquet(path) if Path(path).suffix=='.parquet' else read_csv(path,dtype={'meshcode':str,'prefecture':str},low_memory=False)
    d['meshcode']=d.meshcode.astype(str).str.zfill(8)
    d['prefecture']=d.prefecture.astype(str).map(lambda s:'|'.join(x.zfill(2) for x in s.split('|')))
    if not d.meshcode.is_unique: raise ValueError('Duplicate mesh codes')
    return d

def mesh_codes(lat,lon):
    a=np.floor(np.asarray(lat)*120+1e-9).astype('int64'); b=np.floor((np.asarray(lon)-100)*80+1e-9).astype('int64')
    return pd.Series(a//80*1000000+b//80*10000+(a%80//10)*1000+(b%80//10)*100+(a%10)*10+b%10).astype(str).str.zfill(8)

def select_area(d,prefectures,bbox=None):
    if isinstance(prefectures,str): prefectures=[prefectures]
    codes={CODES[x] for x in prefectures} if prefectures!=['全国'] else set(CODES.values())
    r=d[d.prefecture.map(lambda s:bool(codes.intersection(s.split('|'))))]
    if bbox is not None:
        w,s,e,n=bbox; r=r[r.longitude.between(w,e)&r.latitude.between(s,n)]
    if r.empty: raise ValueError('No meshes in selected area')
    return r.copy()

def select_area_regions(d, area_pairs, meshcode_source="common_data/meshcode", exclude_boundary_meshes=False):
    """Select meshes using official third-mesh municipality crosswalks.

    Parameters
    ----------
    area_pairs : list[tuple[str, str | None]]
        E.g. [("東京都", "新宿区"), ("東京都", "中央区"),
              ("長野県", "松本市")].  Region None or "*" selects
        all municipalities in that prefecture. Unknown regions fail.
    meshcode_source : path
        Directory of extracted 01.csv..47.csv or meshcode.zip.
        Source files are Shift-JIS/CP932.

    exclude_boundary_meshes : bool
        If True, exclude meshes also registered to any unselected municipality
        in the nationwide crosswalk. Shared meshes within selected areas remain.
        This is a crosswalk-based rule, not a geometric containment test.
    """
    if not isinstance(area_pairs, (list, tuple)) or not area_pairs:
        raise ValueError('AREA_PAIRS に (都道府県名, 市区町村名) の組を1件以上指定してください。')
    source = Path(meshcode_source)
    if not source.exists():
        raise FileNotFoundError(f'メッシュ・自治体対応表がありません: {source}')
    selected = set()
    selected_municipalities = set()
    cache = {}
    for entry in area_pairs:
        if not isinstance(entry, (list, tuple)) or len(entry) != 2:
            raise ValueError(f'地域指定は (都道府県名, 市区町村名) のペアにしてください: {entry!r}')
        prefecture, region = entry
        if prefecture not in CODES:
            raise ValueError(f'都道府県名が不正です: {prefecture!r}')
        code = CODES[prefecture]
        if code not in cache:
            filename = f'{code}.csv'
            if source.is_dir():
                file = source / filename
                if not file.is_file():
                    raise FileNotFoundError(f'{prefecture} の対応表 {file} がありません。')
                cross = pd.read_csv(file, encoding='cp932', dtype=str)
            else:
                if not zipfile.is_zipfile(source):
                    raise ValueError(f'ZIP形式の対応表ではありません: {source}')
                with zipfile.ZipFile(source) as z:
                    if filename not in z.namelist():
                        raise FileNotFoundError(f'{source} に {filename} が入っていません。')
                    cross = pd.read_csv(io.BytesIO(z.read(filename)), encoding='cp932', dtype=str)
            required = {'都道府県市区町村コード', '市区町村名', '基準メッシュ・コード'}
            if not required.issubset(cross.columns):
                raise ValueError(f'{filename} の必須列が不足しています: {required - set(cross.columns)}')
            cross['市区町村名'] = cross['市区町村名'].str.strip()
            cross['基準メッシュ・コード'] = cross['基準メッシュ・コード'].str.strip().str.zfill(8)
            cache[code] = cross
        cross = cache[code]
        if region is None or region == '*':
            part = cross
            name = '全域'
        else:
            if not isinstance(region, str) or not region.strip():
                raise ValueError(f'市区町村名が不正です: {region!r}')
            name = region.strip()
            part = cross[cross['市区町村名'].eq(name)]
            if part.empty:
                choices = sorted(cross['市区町村名'].dropna().unique())
                raise ValueError(f'{prefecture} に {name!r} は登録されていません。'
                                 f' 登録されている市区町村: {", ".join(choices)}')
        codes = set(part['基準メッシュ・コード'].dropna())
        if not codes:
            raise ValueError(f'{prefecture} {name}: 対応表にメッシュコードがありません。')
        matched_db = codes.intersection(set(d['meshcode'].astype(str)))
        if not matched_db:
            raise ValueError(f'{prefecture} {name}: 対応表のメッシュが特徴量DBにありません。')
        print(f'{prefecture} {name}: 対応表 {len(codes):,} / DB内 {len(matched_db):,} メッシュ')
        selected.update(matched_db)
        selected_municipalities.update(part['都道府県市区町村コード'].dropna().str.strip().map(lambda x: (code, x)))
    if exclude_boundary_meshes:
        shared = set()
        # Read all prefectures, including unselected ones, to catch prefectural borders.
        for code in CODES.values():
            filename = f'{code}.csv'
            if code in cache:
                cross = cache[code]
            elif source.is_dir():
                cross = pd.read_csv(source / filename, encoding='cp932', dtype=str)
            else:
                with zipfile.ZipFile(source) as z:
                    cross = pd.read_csv(io.BytesIO(z.read(filename)), encoding='cp932', dtype=str)
            mesh = cross['基準メッシュ・コード'].str.strip().str.zfill(8)
            municipality = cross['都道府県市区町村コード'].str.strip()
            allowed = {m for c, m in selected_municipalities if c == code}
            shared.update(mesh[mesh.isin(selected) & ~municipality.isin(allowed)])
        selected.difference_update(shared)
        print(f'境界共有メッシュ除外: {len(shared):,} メッシュ')
    area = d[d['meshcode'].astype(str).isin(selected)].copy()
    if area.empty:
        raise ValueError('指定地域に該当するメッシュがありません。')
    print(f'地域の和集合: {len(area):,} メッシュ')
    return area


def task_feature_exclusions(point_file, task='classification'):
    """Exclude direct OSM proxies of the labels to reduce target leakage."""
    name = Path(point_file).stem.lower()
    if name == 'aed':
        return ['osm_count_emergency_defibrillator', 'osm_count_emergency_total']
    if name == 'bigmall':
        return ['osm_count_shop_mall', 'osm_count_shop_total']
    return []


def filter_population(area, population_only=False, min_population=1):
    """Restrict the analysis area to meshes with known population >= threshold."""
    if not population_only:
        return area.copy()
    if not np.isfinite(min_population) or min_population < 1:
        raise ValueError('MIN_POPULATION must be >= 1')
    population = pd.to_numeric(area['census_population_total'], errors='coerce')
    result = area.loc[population.ge(min_population) & np.isfinite(population)].copy()
    print(f'人口条件: {min_population:g}人以上 / 対象={len(result):,} / 除外={len(area)-len(result):,}')
    if result.empty:
        raise ValueError('人口条件を満たすメッシュがありません。')
    return result

def feature_groups(d):
    prefixes={'Elevation':'elev_','Census':'census_','OSM area':'osm_area_','OSM length':'osm_length_','OSM count':'osm_count_'}
    return {k:[c for c in d if c.startswith(v)] for k,v in prefixes.items()}

def show(fig,path=None):
    if path is not None:
        path=Path(path); path.parent.mkdir(parents=True,exist_ok=True); fig.savefig(path,dpi=150,bbox_inches='tight')
    from IPython.display import display
    display(fig); plt.close(fig)

def polygons(d):
    c=d.meshcode.astype(str); a=c.str[:2].astype(int)*2/3+c.str[4].astype(int)/12+c.str[6].astype(int)/120; b=100+c.str[2:4].astype(int)+c.str[5].astype(int)/8+c.str[7].astype(int)/80
    x=b.to_numpy(); y=a.to_numpy(); return np.stack([np.column_stack([x,y]),np.column_stack([x+1/80,y]),np.column_stack([x+1/80,y+1/120]),np.column_stack([x,y+1/120])],axis=1)


def _base_map(d, points=None):
    import folium

    if d.empty:
        raise ValueError('No meshes to map')

    m = folium.Map(
        location=[float(d.latitude.mean()), float(d.longitude.mean())],
        tiles=None,
        prefer_canvas=True,
        control_scale=True
    )

    folium.TileLayer(
        tiles='https://cyberjapandata.gsi.go.jp/xyz/pale/{z}/{x}/{y}.png',
        attr='国土地理院',
        name='地理院地図（淡色）',
        max_zoom=18
    ).add_to(m)

    folium.TileLayer(
        tiles='https://cyberjapandata.gsi.go.jp/xyz/std/{z}/{x}/{y}.png',
        attr='国土地理院',
        name='地理院地図（標準）',
        max_zoom=18,
        show=False
    ).add_to(m)

    # 観測地点に合わせて初期表示範囲を設定
    if points is not None and not points.empty:
        m.fit_bounds([
            [float(points.lat.min()), float(points.lon.min())],
            [float(points.lat.max()), float(points.lon.max())]
        ], padding=(30, 30), max_zoom=13)

    else:
        v = polygons(d)
        m.fit_bounds([
            [float(v[:, :, 1].min()), float(v[:, :, 0].min())],
            [float(v[:, :, 1].max()), float(v[:, :, 0].max())]
        ])

    return m

def _mesh_layer(m,d,colors,name,column=None,opacity=.5):
    import folium
    layer=folium.FeatureGroup(name=name).add_to(m)
    vals=d[column].tolist() if column else [None]*len(d)
    for code,vertices,color,value in zip(d.meshcode,polygons(d),colors,vals):
        w,s=vertices[0]; e,n=vertices[2]
        label=f'Mesh: {code}'
        if column: label+=f' | {column}: {value}'
        folium.Rectangle(bounds=[[float(s),float(w)],[float(n),float(e)]],
                         color=color,weight=0,fill=True,fill_color=color,
                         fill_opacity=opacity,tooltip=label).add_to(layer)

def _point_layer(m,points):
    import folium
    if points is None or points.empty: return
    # One GeoJSON MultiLineString per observation, rendered on a canvas.
    features=[]
    for lat,lon in points[['lat','lon']].drop_duplicates().itertuples(index=False,name=None):
        dy=.00075; dx=dy/max(.2,np.cos(np.deg2rad(lat)))
        features.append({'type':'Feature','properties':{},'geometry':{'type':'MultiLineString','coordinates':[[[lon-dx,lat-dy],[lon+dx,lat+dy]],[[lon-dx,lat+dy],[lon+dx,lat-dy]]]}})
    folium.GeoJson({'type':'FeatureCollection','features':features},name='観測地点（×）',style_function=lambda f:{'color':'#111111','weight':2.5,'opacity':.85}).add_to(m)

def _legend(m,title,entries):
    from branca.element import Element
    import html
    rows=''.join(f'<div><span style="display:inline-block;width:15px;height:15px;background:{c};opacity:{a};margin-right:6px"></span>{html.escape(str(t))}</div>' for c,t,a in entries)
    m.get_root().html.add_child(Element(f'<div style="position:fixed;bottom:25px;left:15px;z-index:9999;background:white;padding:10px;border:1px solid #aaa;color:#222;font-size:12px"><b>{html.escape(title)}</b>{rows}</div>'))

def _finish_map(m, path=None):
    import folium
    from IPython.display import display
    from branca.element import Element

    folium.LayerControl().add_to(m)

    # 地図の表示領域を初期化後に再計算
    map_name = m.get_name()
    
    m.get_root().script.add_child(Element(f"""
        [500, 1500, 3000, 5000].forEach(function(delay) {{
            setTimeout(function() {{
                {map_name}.invalidateSize();
            }}, delay);
        }});
    """))
    if path is not None:
        path = Path(path).with_suffix('.html')
        path.parent.mkdir(parents=True, exist_ok=True)
        m.save(str(path))

    display(m)

    
def mesh_map(d,column=None,points=None,path=None,risk=False,title=None,signed=False):
    from matplotlib.colors import to_hex
    m=_base_map(d, points=points)
    if column is None:
        _mesh_layer(m,d,['#dddddd']*len(d),'対象メッシュ',opacity=.15)
    else:
        values=pd.to_numeric(d[column],errors='coerce').to_numpy(float)
        if risk:
            colors=[COLORS[min(4,max(0,int(v*5)))] if np.isfinite(v) else '#aaaaaa' for v in values]
            entries=[(COLORS[i],f'{label} ({i/5:.1f}–{(i+1)/5:.1f})',.5) for i,label in reversed(list(enumerate(['低い','可能性あり','やや高い','高い','非常に高い'])))]
        else:
            finite=values[np.isfinite(values)]; lo=float(finite.min()) if len(finite) else 0.; hi=float(finite.max()) if len(finite) else 1.
            if signed:
                bound = max(abs(lo), abs(hi), 1e-9)
                lo, hi = -bound, bound
                cmap=plt.get_cmap('RdBu_r')
            else:
                cmap=plt.get_cmap('viridis')
            scale=hi-lo or 1.
            colors=[to_hex(cmap(np.clip((v-lo)/scale,0,1))) if np.isfinite(v) else '#aaaaaa' for v in values]
            entries=[(to_hex(cmap(t)),f'{lo+t*(hi-lo):,.3g}',.5) for t in [1.,.75,.5,.25,0.]]
        _mesh_layer(m,d,colors,column,column,opacity=.5)
        _legend(m,title or column,entries+[('#aaaaaa','欠損',.5)])
    _point_layer(m,points)
    return _finish_map(m,path)

def check_points(path):
    raw=read_csv(path); p=raw[['lat','lon']].apply(pd.to_numeric,errors='coerce'); valid=p.lat.between(20,46)&p.lon.between(122,154)
    print('Input rows:',len(raw),'missing/non-numeric:',p.isna().sum().to_dict(),'invalid or outside Japan bounds:',int((~valid).sum()))
    return p.loc[valid].copy(),raw.loc[~valid].copy()

def match_points(p,d,area):
    p=p.copy(); p['meshcode']=mesh_codes(p.lat,p.lon).to_numpy(); known=p.meshcode.isin(d.meshcode); inside=p.meshcode.isin(area.meshcode)
    p['status']=np.select([~known,known&~inside],['not_in_database','outside_area'],default='matched')
    print(p.groupby('status').agg(points=('meshcode','size'),unique_meshes=('meshcode','nunique')))
    return p[p.status=='matched'].copy(),p[p.status!='matched'].copy()

def sample_meshes(area, p, inhabited_only=True, seed=42,
                  target_mode="binary", lower_pct=30, upper_pct=30):
    """Sample balanced classes using presence or event-count quantiles.

    Quantile mode includes zero counts; equal counts are never split across classes.
    In quantile mode inhabited_only applies to both classes.
    """
    counts = p.meshcode.value_counts()
    labels = area[['meshcode']].copy()
    labels['event_count'] = labels.meshcode.map(counts).fillna(0).astype(int)
    inhabited = area.loc[area.inhabited.eq(1), 'meshcode'] if inhabited_only else None
    if target_mode == 'binary':
        pos = labels[labels.event_count > 0].copy()
        neg = labels[labels.event_count == 0].copy()
        if inhabited_only:
            neg = neg[neg.meshcode.isin(inhabited)].copy()
    elif target_mode == 'quantile':
        if not (0 < lower_pct < 100 and 0 < upper_pct < 100 and lower_pct + upper_pct <= 100):
            raise ValueError('上下の割合は正で、合計100%以下にしてください。')
        if inhabited_only:
            labels = labels[labels.meshcode.isin(inhabited)].copy()
        if labels.empty:
            raise ValueError('分位点を計算する対象メッシュがありません。')
        lo = labels.event_count.quantile(lower_pct / 100)
        hi = labels.event_count.quantile(1 - upper_pct / 100)
        print(f'分位点計算対象: {len(labels):,} メッシュ（0件を含む）')
        print(f'下位{lower_pct:g}%: {lo:g}件以下 / 上位{upper_pct:g}%: {hi:g}件以上')
        if lo >= hi:
            raise ValueError('上下の分位点が重複しています。割合を小さくするか binary を使用してください。')
        neg = labels[labels.event_count <= lo].copy()
        pos = labels[labels.event_count >= hi].copy()
        print(f'実際の候補割合: 下位={len(neg)/len(labels):.1%}, 上位={len(pos)/len(labels):.1%}（同数の観測件数を含む）')
    else:
        raise ValueError('target_mode must be binary or quantile')
    pos['label'] = 1
    neg['label'] = 0
    n = min(len(pos), len(neg))
    if n == 0:
        raise ValueError(f'Cannot sample 1:1: positives={len(pos)}, negatives={len(neg)}')
    print(f'候補数: 正例={len(pos):,}, 負例={len(neg):,}')
    pos_sample = pos.sample(n, random_state=seed) if len(pos) > n else pos
    neg_sample = neg.sample(n, random_state=seed) if len(neg) > n else neg
    print(f'抽出後: 正例={n:,}, 負例={n:,}, 合計={2*n:,}')
    return pd.concat([pos_sample, neg_sample], ignore_index=True)

def count_targets(area, points):
    """One target per eligible mesh, including zero-event meshes."""
    counts = points['meshcode'].value_counts()
    table = area[['meshcode']].copy()
    table['event_count'] = table['meshcode'].map(counts).fillna(0).astype(int)
    return table


def make_features(samples, area, task='classification', exclude_features=None):
    exclude = set(exclude_features or [])
    cols = [c for group in feature_groups(area).values() for c in group
            if c not in exclude and c != 'census_confidentiality_code']
    if not cols:
        raise ValueError('使用可能な特徴量がありません。')
    t = samples.merge(area[['meshcode'] + cols], on='meshcode', validate='1:1')
    X = t[cols].apply(pd.to_numeric, errors='coerce').replace([np.inf,-np.inf],np.nan)
    target_col = 'event_count' if task == 'regression' else 'label'
    if target_col not in t:
        raise ValueError(f'目的変数 {target_col} がありません。')
    return t, X, t[target_col]


def split_samples(t, X, y, seed=42, task='classification'):
    groups=t.meshcode.astype(str).str[:6]
    splitter=GroupShuffleSplit(n_splits=30,test_size=.25,random_state=seed)
    if task == 'classification':
        for tr,va in splitter.split(X,y,groups):
            if y.iloc[tr].nunique()==y.iloc[va].nunique()==2:
                break
        else:
            raise ValueError('Insufficient spatial blocks with both classes')
        counts=pd.DataFrame({'Train':y.iloc[tr].value_counts(), 'Validation':y.iloc[va].value_counts()}).reindex([0,1]).fillna(0).astype(int)
        print(counts)
        ax=counts.T.plot.bar(rot=0)
        ax.set(ylabel='Number of meshes',title='Class distribution')
        ax.legend(['Negative (0)','Positive (1)'])
        show(ax.figure)
    elif task == 'regression':
        try:
            tr,va=next(splitter.split(X,y,groups))
        except (StopIteration,ValueError) as exc:
            raise ValueError('空間分割に十分なメッシュがありません。') from exc
        print(pd.DataFrame({'Train':[len(tr),float(y.iloc[tr].mean()),int(y.iloc[tr].sum())],
                            'Validation':[len(va),float(y.iloc[va].mean()),int(y.iloc[va].sum())]},
                           index=['メッシュ数','平均件数','総件数']))
    else:
        raise ValueError('task must be classification or regression')
    return tr,va


def fit_evaluate(X,y,tr,va,seed=42,task='classification'):
    cols=X.columns[X.iloc[tr].notna().any()].tolist()
    if not cols:
        raise ValueError('学習可能な特徴量がありません。')
    imp=SimpleImputer(strategy='median')
    a=imp.fit_transform(X.iloc[tr][cols]); b=imp.transform(X.iloc[va][cols])
    yy=y.iloc[va]
    if task == 'classification':
        rf=RandomForestClassifier(n_estimators=300,min_samples_leaf=2,n_jobs=-1,random_state=seed)
        rf.fit(a,y.iloc[tr]); prob=rf.predict_proba(b)[:,1]; pred=prob>=.5
        metrics=pd.Series(dict(accuracy=accuracy_score(yy,pred),precision=precision_score(yy,pred,zero_division=0),
            recall=recall_score(yy,pred,zero_division=0),f1=f1_score(yy,pred,zero_division=0),
            roc_auc=roc_auc_score(yy,prob),average_precision=average_precision_score(yy,prob)))
        fig, ax = plt.subplots(figsize=(5, 4))
        ConfusionMatrixDisplay.from_predictions(yy,pred,ax=ax,cmap='Blues')
        fig.tight_layout(); show(fig)
    elif task == 'regression':
        rf=RandomForestRegressor(n_estimators=300,min_samples_leaf=2,n_jobs=-1,random_state=seed)
        rf.fit(a,y.iloc[tr]); pred=np.maximum(0,rf.predict(b))
        metrics=pd.Series({'mae':mean_absolute_error(yy,pred),
            'rmse':np.sqrt(mean_squared_error(yy,pred)),
            'r2':r2_score(yy,pred) if len(yy)>1 else np.nan,
            'observed_mean':float(yy.mean()),'predicted_mean':float(np.mean(pred)),
            'validation_meshes':len(yy)})
        fig,axs=plt.subplots(1,2,figsize=(10,4))
        axs[0].scatter(yy,pred,s=9,alpha=.45)
        upper=max(float(np.max(yy)),float(np.max(pred)),1.)
        axs[0].plot([0,upper],[0,upper],color='gray',ls='--')
        axs[0].set(xlabel='Observed count',ylabel='Predicted count',title='Validation: actual vs predicted')
        axs[1].hist(np.asarray(yy)-pred,bins=30)
        axs[1].set(xlabel='Observed - predicted',ylabel='Number of meshes',title='Validation residual')
        fig.tight_layout();show(fig)
    else:
        raise ValueError('task must be classification or regression')
    return rf,imp,cols,pd.DataFrame(b,columns=cols),metrics


def explain(rf,b,output,top_n=10,shap_n=1000,seed=42):
    import shap
    out=Path(output); out.mkdir(parents=True,exist_ok=True)
    if top_n<1 or shap_n<1: raise ValueError('Positive SHAP counts required')
    sample=b.sample(min(shap_n,len(b)),random_state=seed); ex=shap.TreeExplainer(rf)(sample); ex=ex[:,:,1] if ex.values.ndim==3 else ex
    importance=pd.Series(np.abs(ex.values).mean(axis=0),index=b.columns).sort_values(ascending=False); importance.to_csv(out/'shap_importance.csv'); top=importance.head(top_n).index.tolist(); ids=[b.columns.get_loc(c) for c in top]; shap.plots.beeswarm(ex[:,ids],max_display=len(ids),show=False); show(plt.gcf(),out/'shap_beeswarm.png')
    for i,c in enumerate(top):
        x=sample[c].to_numpy(); fig,ax=plt.subplots(figsize=(7,5)); sc=ax.scatter(x,ex[:,c].values,c=x,cmap=shap.plots.colors.red_blue,s=18,alpha=.8,edgecolors='none'); ax.axhline(0,color='gray',linestyle='--'); ax.set(xlabel=c,ylabel='SHAP value'); fig.colorbar(sc,ax=ax,label='Feature value'); show(fig,out/f'shap_dependence_{i+1:02d}_{c}.png')
    return importance

def refit_predict(X,y,cols,area,output,seed=42,task='classification',points=None):
    import joblib
    out=Path(output); out.mkdir(parents=True,exist_ok=True)
    imp=SimpleImputer(strategy='median')
    train=imp.fit_transform(X[cols])
    if task == 'classification':
        rf=RandomForestClassifier(n_estimators=300,min_samples_leaf=2,n_jobs=-1,random_state=seed)
    elif task == 'regression':
        rf=RandomForestRegressor(n_estimators=300,min_samples_leaf=2,n_jobs=-1,random_state=seed)
    else:
        raise ValueError('task must be classification or regression')
    rf.fit(train,y)
    joblib.dump(dict(model=rf,imputer=imp,features=cols,task=task),out/'rf.joblib')
    result=area[['meshcode','latitude','longitude','prefecture']].copy()
    scores=[]
    for start in range(0,len(area),50000):
        z=area.iloc[start:start+50000][cols].apply(pd.to_numeric,errors='coerce').replace([np.inf,-np.inf],np.nan)
        transformed=imp.transform(z)
        score=rf.predict_proba(transformed)[:,1] if task=='classification' else np.maximum(0,rf.predict(transformed))
        scores.extend(score)
    col='rf_score' if task=='classification' else 'rf_pred_count'
    result[col]=scores
    if task == 'regression' and points is not None:
        count=points.meshcode.value_counts()
        result['observed_count']=result.meshcode.map(count).fillna(0).astype(int)
        result['residual']=result['observed_count']-result['rf_pred_count']
    result.to_csv(out/'mesh_predictions.csv',index=False)
    return result


def sample_map(area,samples,path=None,points=None):
    m=_base_map(area, points=points)
    labels=area.meshcode.map(samples.set_index('meshcode').label)
    colors=labels.map({0:'#3979bd',1:'#dc453b'}).fillna('#eeeeee').tolist()
    _mesh_layer(m,area,colors,'正例・負例',opacity=.65)
    _legend(m,'サンプリング',[('#dc453b','正例',.65),('#3979bd','負例',.65),('#eeeeee','未抽出',.65)])
    return _finish_map(m,path)


def observed_count_map(area,points,path=None):
    d=count_targets(area,points).merge(area,on='meshcode',validate='1:1')
    return mesh_map(d,'event_count',points=points,path=path,title='Observed events per mesh')
