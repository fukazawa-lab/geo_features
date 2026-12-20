"""Build a reusable JIS third-level mesh database. OSM: ODbL, © OpenStreetMap contributors."""
from pathlib import Path
import io, re, zipfile, warnings, unicodedata
import numpy as np
import pandas as pd
from tqdm.auto import tqdm
import xml.etree.ElementTree as ET
BASE = Path(__file__).resolve().parent
DOWNLOAD = BASE / 'common_data'
EXTRACT = BASE / 'extracted'
CACHE = BASE / 'cache'
for d in (DOWNLOAD, EXTRACT, CACHE): d.mkdir(exist_ok=True)
ELEV_COLS = [
    'mesh_code', 'avg_elevation', 'max_elevation', 'min_elevation',
    'min_elevation_code', 'max_slope_angle', 'max_slope_dir',
    'min_slope_angle', 'min_slope_dir', 'avg_slope_angle'
]
def mesh_bounds(code):
    code = str(code).strip().removesuffix('.0')
    if len(code) != 8 or not code.isdigit():
        raise ValueError(f'Expected an 8-digit third-level mesh code: {code}')
    lat = int(code[:2]) * (2/3)
    lon = int(code[2:4]) + 100
    lat += int(code[4]) * (2/3/8) + int(code[6]) * (2/3/8/10)
    lon += int(code[5]) * (1/8) + int(code[7]) * (1/8/10)
    return lon, lat, lon + 1/80, lat + 1/120


def find_xml_files(folder, pattern):
    # Expand inner archives in place (original notebooks used per-tile ZIPs).
    for zippath in list(folder.rglob('*.zip')):
        destination = zippath.parent / (zippath.stem + '_unpacked')
        if not destination.exists():
            destination.mkdir(parents=True)
            with zipfile.ZipFile(zippath) as z:
                for item in z.infolist():
                    path = (destination / item.filename).resolve()
                    if not path.is_relative_to(destination.resolve()):
                        raise ValueError('Unsafe nested ZIP path')
                    z.extract(item, destination)
    return sorted(folder.rglob(pattern))


def parse_mesh_xmls(folder, pattern, columns, cache_name):
    cache_file = CACHE / cache_name
    if cache_file.exists():
        return pd.read_pickle(cache_file)
    xml_files = find_xml_files(folder, pattern)
    if not xml_files:
        raise FileNotFoundError(f'No files matching {pattern} in {folder}')
    records = []
    for path in tqdm(xml_files, desc=f'Parsing {pattern}'):
        try:
            # iterparse reduces memory usage for large XML collections.
            for _, elem in ET.iterparse(path, events=('end',)):
                if elem.tag.endswith('}tupleList') or elem.tag == 'tupleList':
                    if elem.text:
                        for t in elem.text.split():
                            v = t.split(',')
                            if len(v) == len(columns):
                                records.append(v)
                    elem.clear()
        except ET.ParseError as e:
            warnings.warn(f'Cannot parse {path}: {e}')
    if not records:
        raise ValueError(f'No matching tuples found for {pattern}')
    df = pd.DataFrame(records, columns=columns)
    df['mesh_code'] = df['mesh_code'].astype(str).str.replace(r'\.0$', '', regex=True).str.strip()
    df = df[df['mesh_code'].str.fullmatch(r'\d{8}')].copy()
    for col in columns[1:]:
        df[col] = pd.to_numeric(df[col], errors='coerce')
    df = df.drop_duplicates('mesh_code', keep='first').reset_index(drop=True)
    df.to_pickle(cache_file)
    print(f'{cache_name}: {len(df):,} meshes')
    return df


def load_elevation():
    return parse_mesh_xmls(EXTRACT / 'elevation', 'G04-a-11_*-jgd.xml',
                           ELEV_COLS, 'elevation.pkl')



def census_mesh_column(df):
    """Find the 8-digit mesh code column, including unnamed columns."""

    # Check likely identifier columns first.
    candidates = [
        c for c in df.columns
        if 'メッシュ' in c or 'KEY_CODE' in c.upper()
        or 'KEYCODE' in c.upper() or c.startswith('Unnamed:')
    ]

    # Also check remaining columns if necessary.
    candidates += [c for c in df.columns if c not in candidates]

    for col in candidates:
        values = df[col].dropna().astype(str).str.strip()
        values = values.str.replace(r'\.0$', '', regex=True)

        matches = values.str.fullmatch(r'\d{8}')

        if matches.sum() > 0 and matches.mean() > 0.5:
            return col

    raise KeyError(
        'Could not identify the 8-digit mesh code column.\n'
        + df.iloc[:10, :5].to_string(index=False)
    )



def translate_census_column(name):
    s = unicodedata.normalize("NFKC", str(name)).strip()
    s = re.sub(r"\s+", " ", s)
    s = s.replace("〜", "~").replace("～", "~")

    if s in ("meshcode", "found"):
        return s

    # Population by age and sex
    if "人口" in s:
        sex = "_male" if s.endswith("男") else "_female" if s.endswith("女") else "_total"

        if "外国人" in s:
            return "foreign_population" + sex
        if "人口(総数)" in s:
            return "population" + sex

        m = re.search(r"(\d+)~(\d+)歳人口", s)
        if m:
            return f"population_age_{m.group(1)}_{m.group(2)}{sex}"

        m = re.search(r"(\d+)歳以上人口", s)
        if m:
            return f"population_age_{m.group(1)}_plus{sex}"

    # Household statistics
    household_names = {
        "世帯総数": "households_total",
        "一般世帯数": "households_private",
        "親族のみの世帯数 一般世帯数": "households_relatives_only",
        "核家族世帯数 一般世帯数": "households_nuclear_family",
        "核家族以外の世帯数 一般世帯数": "households_non_nuclear_family",
        "6歳未満世帯員のいる世帯数 一般世帯数": "households_with_children_under_6",
        "65歳以上世帯員のいる世帯数 一般世帯数": "households_with_members_65_plus",
        "高齢単身世帯数 一般世帯数": "households_elderly_single",
        "高齢夫婦世帯数 一般世帯数": "households_elderly_couple",
    }

    if s in household_names:
        return household_names[s]

    m = re.fullmatch(r"(\d+)人世帯数 一般世帯数", s)
    if m:
        return f"households_{m.group(1)}_person"

    if s == "7人以上世帯数 一般世帯数":
        return "households_7_plus_persons"

    m = re.fullmatch(
        r"世帯主の年齢が(\d+)~(\d+)歳の1人世帯数 一般世帯数", s
    )
    if m:
        return f"single_person_households_head_age_{m.group(1)}_{m.group(2)}"

    return s


def mesh_codes(lat, lon):
    a=np.floor(np.asarray(lat,dtype=float)*120+1e-9).astype('int64')
    b=np.floor((np.asarray(lon,dtype=float)-100)*80+1e-9).astype('int64')
    return pd.Series(a//80*1000000+b//80*10000+(a%80//10)*1000+(b%80//10)*100+(a%10)*10+b%10).astype(str).str.zfill(8)

def read_csv(source, **kw):
    for enc in ('utf-8-sig','cp932'):
        try:
            if hasattr(source,'seek'): source.seek(0)
            return pd.read_csv(source,encoding=enc,**kw)
        except UnicodeDecodeError: pass
    raise ValueError('Unknown CSV encoding')

def mesh_index(prefectures):
    rows=[]
    with zipfile.ZipFile(DOWNLOAD/'meshcode.zip') as z:
        for pref in prefectures:
            pref=str(pref).zfill(2)
            names=[n for n in z.namelist() if Path(n).name==pref+'.csv']
            if len(names)!=1: raise ValueError(f'Missing/ambiguous prefecture {pref}')
            t=read_csv(io.BytesIO(z.read(names[0])),header=None,dtype=str)
            cols=[c for c in t if t[c].str.strip().str.fullmatch(r'\d{4}[0-7]{2}\d{2}[*＊]?',na=False).any()]
            if len(cols)!=1: raise ValueError(f'Ambiguous mesh column {pref}')
            s=t[cols[0]].str.strip().str.rstrip('*＊'); s=s[s.str.fullmatch(r'\d{4}[0-7]{2}\d{2}').fillna(False)].unique()
            rows.extend((v,pref) for v in s)
    d=pd.DataFrame(rows,columns=['meshcode','prefecture'])
    d=d.groupby('meshcode',as_index=False).prefecture.agg(lambda x:'|'.join(sorted(set(x))))
    bounds=np.array([mesh_bounds(c) for c in d.meshcode]); d['latitude']=(bounds[:,1]+bounds[:,3])/2; d['longitude']=(bounds[:,0]+bounds[:,2])/2
    return d

def population():
    rows=[]
    with zipfile.ZipFile(DOWNLOAD/'census_2020.zip') as outer:
        for name in tqdm(outer.namelist(),desc='Census'):
            if not name.lower().endswith('.zip'): continue
            with zipfile.ZipFile(io.BytesIO(outer.read(name))) as z:
                for member in z.namelist():
                    if not member.lower().endswith('.txt'): continue
                    t=read_csv(io.BytesIO(z.read(member)),skiprows=1,dtype=str); t.columns=t.columns.str.strip()
                    key=census_mesh_column(t)
                    cols={c:'census_'+translate_census_column(c) for c in t if translate_census_column(c).startswith(('population','foreign_population','households','single_person_households'))}
                    if 'census_population_total' not in cols.values(): raise ValueError(f'Population column missing: {member}')
                    a=t[list(cols)].rename(columns=cols).apply(lambda s:pd.to_numeric(s.str.replace(',',''),errors='coerce'))
                    a['meshcode']=t[key].str.strip(); a['census_confidentiality_code']=pd.to_numeric(t.get('Unnamed: 1',pd.Series(np.nan,index=t.index)),errors='coerce')
                    rows.append(a[a.meshcode.str.fullmatch(r'\d{8}').fillna(False)])
    return pd.concat(rows,ignore_index=True).drop_duplicates('meshcode')

def elevation():
    target=EXTRACT/'elevation'; target.mkdir(exist_ok=True)
    if not (target/'.complete').exists():
        with zipfile.ZipFile(DOWNLOAD/'elevation.zip') as z:
            for n in z.namelist():
                if not (target/n).resolve().is_relative_to(target.resolve()): raise ValueError('Unsafe ZIP')
                z.extract(n,target)
        (target/'.complete').touch()
    d=load_elevation().drop(columns=['min_elevation_code','max_slope_dir','min_slope_dir'])
    d=d.rename(columns={c:'elev_'+c for c in d if c!='mesh_code'}).rename(columns={'mesh_code':'meshcode'})
    for c in d.columns[1:]: d.loc[d[c]<=-999,c]=np.nan
    return d

# Fixed, auditable OSM feature vocabulary. Values are literal OSM tags.
AREA = {
 'landuse':'forest farmland farmyard orchard vineyard meadow grass residential commercial industrial retail construction brownfield greenfield cemetery railway port quarry landfill recreation_ground greenhouse_horticulture allotments plant_nursery',
 'natural':'wood water wetland scrub grassland heath bare_rock sand beach mud scree shingle',
 'water':'lake pond river reservoir canal basin wastewater fish_pass',
 'building':'yes house detached apartments residential commercial retail industrial warehouse school hospital church temple greenhouse office garage shed',
 'amenity':'school university college kindergarten hospital parking grave_yard townhall prison',
 'leisure':'park garden golf_course pitch stadium playground sports_centre swimming_pool nature_reserve',
 'tourism':'camp_site zoo aquarium', 'aeroway':'aerodrome apron runway', 'power':'plant substation', 'man_made':'wastewater_plant works', 'crop':'rice tea',
}
LENGTH = {
 'highway':'motorway trunk primary secondary tertiary unclassified residential service living_street track path footway cycleway steps pedestrian bridleway motorway_link trunk_link primary_link secondary_link tertiary_link road busway construction',
 'waterway':'river stream canal drain ditch tidal_channel', 'railway':'rail subway tram light_rail monorail narrow_gauge funicular',
 'natural':'coastline cliff tree_row', 'barrier':'fence wall hedge retaining_wall guard_rail', 'man_made':'embankment pipeline dyke', 'power':'line minor_line cable', 'aerialway':'cable_car gondola chair_lift drag_lift',
 'surface':'asphalt concrete paved paving_stones gravel fine_gravel unpaved dirt ground sand compacted', 'bridge':'yes', 'tunnel':'yes', 'oneway':'yes', 'lit':'yes', 'lanes':'1 2 3 4 6', 'maxspeed':'20 30 40 50 60 80 100',
}
COUNT = {
 'building':AREA['building'], 'highway':'traffic_signals crossing stop give_way street_lamp bus_stop motorway_junction turning_circle speed_camera',
 'railway':'station halt tram_stop level_crossing crossing subway_entrance', 'public_transport':'station platform stop_position',
 'amenity':'parking bicycle_parking fuel charging_station taxi restaurant cafe fast_food bar pub food_court bank atm kindergarten school university college library hospital clinic doctors dentist pharmacy veterinary nursing_home social_facility townhall post_office police fire_station courthouse toilets bench drinking_water waste_basket shelter cinema theatre arts_centre community_centre place_of_worship marketplace bicycle_rental car_rental car_wash recycling prison public_bath',
 'shop':'convenience supermarket greengrocer butcher seafood bakery alcohol clothes books electronics furniture florist doityourself bicycle sports hairdresser beauty laundry dry_cleaning car_repair car shoes department_store mall hardware stationery optician jewelry gift pet toys confectionery beverages mobile_phone computer variety_store cosmetics second_hand',
 'healthcare':'hospital clinic doctor dentist pharmacy physiotherapist laboratory rehabilitation optometrist',
 'emergency':'defibrillator fire_hydrant assembly_point phone access_point', 'historic':'monument memorial castle ruins archaeological_site wayside_shrine',
 'tourism':'attraction viewpoint information museum gallery hotel guest_house hostel camp_site caravan_site zoo aquarium motel',
 'leisure':'sports_centre swimming_pool pitch golf_course park garden playground stadium fitness_centre nature_reserve', 'sport':'tennis baseball soccer basketball swimming golf volleyball athletics',
 'power':'plant substation generator tower pole', 'man_made':'tower mast works wastewater_plant water_tower windmill lighthouse', 'natural':'tree peak spring waterfall cave_entrance volcano saddle',
 'office':'company government it estate_agent lawyer insurance accountant association', 'craft':'carpenter electrician metal_construction tailor plumber shoemaker', 'aeroway':'aerodrome helipad', 'aerialway':'station', 'barrier':'gate bollard lift_gate', 'place':'city town village hamlet suburb', 'military':'bunker barracks', 'geological':'moraine palaeontological_site', 'religion':'shinto buddhist christian',
}
ROAD_ATTRIBUTES={'surface','bridge','tunnel','oneway','lit','lanes','maxspeed'}

def prepare_osm(pbf):
    """Reuse the V1 GeoPackage; extract missing points separately from the same PBF."""
    import subprocess, shutil
    pbf=Path(pbf); stem=pbf.stem+'_'+str(pbf.stat().st_size)+'_'+str(pbf.stat().st_mtime_ns)
    gpkg=CACHE/(stem+'.gpkg'); points=CACHE/(stem+'_points.gpkg')
    if not shutil.which('ogr2ogr'): raise RuntimeError('Install gdal-bin first')
    for target,layers in [(gpkg,['lines','multipolygons']),(points,['points'])]:
        if target.exists(): continue
        tmp=target.with_suffix('.tmp.gpkg'); tmp.unlink(missing_ok=True)
        subprocess.run(['ogr2ogr','-f','GPKG',str(tmp),str(pbf),*layers,'-oo','INTERLEAVED_READING=YES'],check=True)
        tmp.rename(target)
    return gpkg,points

def _parts(geom, kind):
    if geom is None or geom.is_empty: return
    if geom.geom_type==kind: yield geom
    elif hasattr(geom,'geoms'):
        for part in geom.geoms: yield from _parts(part,kind)

def osm_features(mesh,pbf,batch_size=20000,modes=('area','length','count')):
    import geopandas as gpd, shapely, pyogrio, hashlib
    from pyproj import Geod
    gpkg,points=prepare_osm(pbf); geod=Geod(ellps='WGS84')
    specs=[(mode,k,v) for mode,table in [('area',AREA),('length',LENGTH),('count',COUNT)] if mode in modes for k,values in table.items() for v in ['total']+values.split()]
    def col(mode,k,v): return f'osm_{mode}_{k}_{v}'+{'area':'_m2','length':'_m','count':''}[mode]
    columns=[col(*x) for x in specs]; outputs=[]
    cache=CACHE/('osm_v2_'+hashlib.sha256((str(gpkg)+repr(specs)+'v2.2'+repr(modes)).encode()).hexdigest()[:16]); cache.mkdir(exist_ok=True)
    def tags(f,k):
        s=f[k].fillna('').astype(str) if k in f else pd.Series('',index=f.index)
        if 'other_tags' in f: s=s.mask(s.eq(''),f.other_tags.str.extract(r'"'+re.escape(k)+r'"=>"([^"\\]*)"',expand=False).fillna(''))
        return s
    for tile,d in tqdm(mesh.groupby(mesh.meshcode.str[:4]),desc='OSM primary mesh tiles V2'):
        signature=hashlib.sha256('|'.join(sorted(d.meshcode)).encode()).hexdigest()[:12]; dest=cache/f'{tile}_{signature}.pkl'
        if dest.exists(): outputs.append(pd.read_pickle(dest)); continue
        bounds=np.array([mesh_bounds(c) for c in d.meshcode]); g=gpd.GeoDataFrame({'meshcode':d.meshcode.to_numpy()},geometry=shapely.box(*bounds.T),crs=4326)
        out=pd.DataFrame(0.,index=d.meshcode,columns=columns)
        # Spatial intersection once per layer, not once per feature category.
        for layer,source,kind,table,mode in [('lines',gpkg,'LineString',LENGTH,'length'),('multipolygons',gpkg,'Polygon',AREA,'area'),('points',points,'Point',COUNT,'count')]:
            if mode not in modes and not (mode=='area' and 'count' in modes): continue
            f=pyogrio.read_dataframe(source,layer=layer,bbox=tuple(g.total_bounds))
            if f.empty: continue
            f=f.reset_index(drop=True); tagmap={k:tags(f,k) for k in set(table)|({'highway'} if mode=='length' else set())| (set(COUNT) if mode=='area' else set())}
            # Count point and polygon representations separately by OSM object; no line segment counts.
            if mode in ('area','count') and 'count' in modes:
                for k,values in COUNT.items():
                    t=tagmap[k]; valid=t.ne('') & t.ne('no')
                    for i in f.index[valid]:
                        geom=f.geometry.iloc[i]
                        if geom is None or geom.is_empty: continue
                        pt=geom if mode=='count' else geom.representative_point(); code=mesh_codes([pt.y],[pt.x]).iloc[0]
                        if code not in out.index: continue
                        out.at[code,col('count',k,'total')]+=1
                        if t[i] in values.split(): out.at[code,col('count',k,t[i])]+=1
            if mode=='count' or mode not in modes: continue
            records=[]
            for i,geom in enumerate(shapely.make_valid(f.geometry.array)):
                for part in _parts(geom,kind): records.append((i,part))
            if not records: continue
            clean=gpd.GeoDataFrame({'fid':[r[0] for r in records]},geometry=[r[1] for r in records],crs=4326)
            joined=gpd.overlay(g,clean,how='intersection',keep_geom_type=False)
            buckets={}
            for code,i,geom in zip(joined.meshcode,joined.fid,joined.geometry):
                cats=[]
                for k,values in table.items():
                    v=tagmap[k].iloc[i]
                    if not v or v=='no' or (k in ROAD_ATTRIBUTES and not tagmap['highway'].iloc[i]): continue
                    cats.append(col(mode,k,'total'))
                    if v in values.split(): cats.append(col(mode,k,v))
                if not cats: continue
                if mode=='length':
                    val=0.
                    for part in _parts(geom,kind):
                        pt=part.interpolate(.5,normalized=True)
                        if mesh_codes([pt.y],[pt.x]).iloc[0]==code: val+=geod.geometry_length(part)
                    for c in cats: out.at[code,c]+=val
                else:
                    for c in cats: buckets.setdefault((code,c),[]).append(geom)
            for (code,c),geoms in buckets.items():
                out.at[code,c]=sum(abs(geod.geometry_area_perimeter(shapely.orient_polygons(x))[0]) for x in _parts(shapely.union_all(geoms),'Polygon'))
        result=out.rename_axis('meshcode').reset_index(); tmp=dest.with_suffix('.tmp'); result.to_pickle(tmp); tmp.replace(dest); outputs.append(result)
    return pd.concat(outputs,ignore_index=True)

def build_database(pbf,output=BASE/'japan_mesh_features.csv',prefectures=range(1,48)):
    output=Path(output); output.parent.mkdir(parents=True,exist_ok=True)
    d=mesh_index(prefectures).merge(elevation(),on='meshcode',how='left',validate='1:1').merge(population(),on='meshcode',how='left',validate='1:1')
    d['inhabited']=np.where(d.census_population_total.notna(),(d.census_population_total>0).astype(float),np.nan)
    osm=osm_features(d.sort_values('meshcode'),pbf); d=d.merge(osm,on='meshcode',validate='1:1')
    for mode in ('area','length','count'):
        osm[['meshcode']+[c for c in osm if c.startswith('osm_'+mode+'_')]].to_csv(output.parent/f'osm_{mode}.csv',index=False)
    rows=[]
    for mode,table,unit in [('area',AREA,'m2'),('length',LENGTH,'m'),('count',COUNT,'objects')]:
        for k,values in table.items():
            for v in ['total']+values.split():
                c=f'osm_{mode}_{k}_{v}'+{'area':'_m2','length':'_m','count':''}[mode]
                rows.append(dict(feature=c,key=k,value=v,aggregation=mode,unit=unit,nonzero_meshes=int((osm[c]>0).sum()),nonzero_rate=float((osm[c]>0).mean())))
    pd.DataFrame(rows).to_csv(output.parent/'feature_dictionary.csv',index=False,encoding='utf-8-sig')
    d.to_csv(output,index=False,encoding='utf-8-sig')
    try: d.to_parquet(output.with_suffix('.parquet'),index=False)
    except ImportError: warnings.warn('Install pyarrow for Parquet output')
    return d

def plot_mesh(df, columns, output='mesh_map.html', max_meshes=50000):
    import folium, matplotlib as mpl
    from branca.colormap import LinearColormap
    if isinstance(columns,str): columns=[columns]
    if len(df)>max_meshes: raise ValueError('Select prefecture/bbox before interactive map; too many meshes')
    if df.empty: raise ValueError('No meshes to plot')
    m=folium.Map(location=[df.latitude.mean(),df.longitude.mean()],tiles='OpenStreetMap',prefer_canvas=True)
    for i,c in enumerate(columns):
        v=pd.to_numeric(df[c],errors='coerce'); valid=v.dropna()
        if valid.empty: continue
        lo,hi=valid.quantile([.02,.98]); hi=max(hi,lo+1e-9); colors=[mpl.colors.to_hex(mpl.colormaps['viridis'](x)) for x in np.linspace(0,1,8)]; scale=LinearColormap(colors,vmin=lo,vmax=hi,caption=c)
        layer=folium.FeatureGroup(name=c,show=i==0)
        for code,val in zip(df.meshcode,v):
            w,s,e,n=mesh_bounds(code); folium.Rectangle([[s,w],[n,e]],stroke=False,fill=True,fill_opacity=.75,fill_color=scale(float(np.clip(val,lo,hi))) if pd.notna(val) else '#aaaaaa',tooltip=f'{code}: {val:.3g}').add_to(layer)
        layer.add_to(m)
        if i==0: scale.add_to(m)
    folium.LayerControl().add_to(m); m.fit_bounds([[df.latitude.min(),df.longitude.min()],[df.latitude.max(),df.longitude.max()]]); m.save(str(output)); return m

if __name__=='__main__':
    import argparse
    a=argparse.ArgumentParser(); a.add_argument('--pbf',required=True); a.add_argument('--output',default='japan_mesh_features.csv'); a.add_argument('--prefectures',nargs='+',default=list(range(1,48))); args=a.parse_args(); build_database(args.pbf,args.output,args.prefectures)
