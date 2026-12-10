"""Meteoguess - Parte 1: dataset de modelado y baselines (Guillermo Briones)."""
import argparse
import hashlib
import json
import math
import platform
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.dummy import DummyRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import TimeSeriesSplit

FRECUENCIA = '5min'
HORIZONTES_MIN = (5, 10, 15, 20)
MAX_HORIZONTE_MIN = 20
TARGET_PRINCIPAL = 'wind_speed_kmh_target_15'
COLUMNA_PERSISTENCIA = 'wind_speed_kmh'
N_SPLITS = 5
COBERTURA_MIN_PCT = 95.0  # criterio de aceptación propuesto en esta revisión
RADIO_MAX_KM = 4.5  # comprobación espacial de la selección previa, no óptimo global
ESTACIONES = ['San Nicolaas', 'Savaneta', 'Arikok National Park',
              'Queen Beatrix Airport', 'Alto Vista']
VARIABLES = ['temperature_c', 'humidity_pct', 'wind_speed_kmh',
             'wind_direction_deg', 'pressure_hpa', 'precipitation_mm',
             'visibility_km', 'uv_index']
API = ['solar_shortwave_wm2', 'solar_direct_wm2', 'solar_diffuse_wm2',
       'wind_speed_100m_kmh', 'wind_direction_100m_deg']
LAGS = [f'wind_speed_kmh_lag_{m}' for m in HORIZONTES_MIN]
TARGETS = [f'wind_speed_kmh_target_{m}' for m in HORIZONTES_MIN]


def cargar_estaciones(ruta):
    estaciones = pd.read_json(ruta).rename(columns={'id': 'station_id', 'name': 'station_name'})
    columnas = ['station_id', 'station_name', 'latitude', 'longitude', 'elevation_m', 'district', 'code', 'is_active']
    estaciones = estaciones[columnas]
    if estaciones['station_id'].isna().any() or estaciones['station_id'].duplicated().any():
        raise ValueError('Identificadores de estación nulos o duplicados.')
    if estaciones['station_name'].duplicated().any():
        raise ValueError('Nombres de estación duplicados.')
    if not (estaciones['latitude'].between(-90, 90) & estaciones['longitude'].between(-180, 180)).all():
        raise ValueError('Coordenadas inválidas.')
    elegidas = estaciones[estaciones['station_name'].isin(ESTACIONES)]
    if len(elegidas) != len(ESTACIONES) or not elegidas['is_active'].eq(True).all():
        raise ValueError('Faltan estaciones seleccionadas o alguna no está activa.')
    return estaciones


def distancia_km(a, b):
    lat1, lat2 = math.radians(a.latitude), math.radians(b.latitude)
    dlat = lat2 - lat1
    dlon = math.radians(b.longitude - a.longitude)
    h = math.sin(dlat / 2)**2 + math.cos(lat1)*math.cos(lat2)*math.sin(dlon / 2)**2
    return 6371 * 2 * math.asin(min(1, math.sqrt(h)))


def auditoria_espacial(estaciones):
    seleccion = list(estaciones[estaciones.station_name.isin(ESTACIONES)].itertuples())
    filas = []
    for e in estaciones.itertuples():
        d, cercana = min((distancia_km(e, s), s.station_name) for s in seleccion)
        filas.append({'station_id': e.station_id, 'station_name': e.station_name,
                      'activa': bool(e.is_active), 'seleccionada': e.station_name in ESTACIONES,
                      'elevation_m': e.elevation_m, 'estacion_seleccionada_mas_cercana': cercana,
                      'distancia_km': round(d, 3), 'dentro_radio_4_5_km': d <= RADIO_MAX_KM})
    return pd.DataFrame(filas)


def registros_json(fichero):
    # Lectura incremental de un array JSON, sin cargar los 478 MiB a la vez.
    dec = json.JSONDecoder()
    buffer = ''
    inicio = False
    fin = False
    while not fin:
        bloque = fichero.read(1024 * 1024)
        buffer += bloque
        pos = 0
        while True:
            while pos < len(buffer) and buffer[pos].isspace():
                pos += 1
            if pos == len(buffer):
                break
            if not inicio:
                if buffer[pos] != '[':
                    raise ValueError('Se esperaba un array JSON.')
                inicio = True
                pos += 1
                continue
            if buffer[pos] == ']':
                fin = True
                break
            if buffer[pos] == ',':
                pos += 1
                continue
            try:
                obj, pos = dec.raw_decode(buffer, pos)
            except json.JSONDecodeError:
                if not bloque:
                    raise ValueError('JSON incompleto o inválido.')
                break
            yield obj
        buffer = buffer[pos:]
        if not bloque and not fin:
            raise ValueError('JSON incompleto.')


def auditoria_lecturas(ruta, estaciones):
    """Auditoría opcional de las 12 estaciones antes de cualquier selección.
    Usa los mismos filtros de temperatura/humedad y keep=first que dataset.py.
    """
    import io
    from contextlib import ExitStack
    datos = {sid: {'brutas': 0, 'duplicados': 0, 'fuera_rango': 0,
                   'viento_invalido': 0, 'nulos': 0, 'fechas': set(), 'validas': set()}
             for sid in estaciones.station_id}
    desconocidas = 0
    with ExitStack() as stack:
        if str(ruta).lower().endswith('.zip'):
            z = stack.enter_context(zipfile.ZipFile(ruta))
            archivos = [n for n in z.namelist() if n.endswith('.json')]
            if len(archivos) != 1:
                raise ValueError('El ZIP debe contener un único JSON de lecturas.')
            f = stack.enter_context(io.TextIOWrapper(z.open(archivos[0]), encoding='utf-8-sig'))
        else:
            f = stack.enter_context(open(ruta, encoding='utf-8-sig'))
        for r in registros_json(f):
            if r.get('station_id') not in datos:
                desconocidas += 1
                continue
            d = datos[r['station_id']]
            d['brutas'] += 1
            if any(r.get(c) is None for c in VARIABLES):
                d['nulos'] += 1
            fecha = r.get('timestamp')
            if fecha in d['fechas']:
                d['duplicados'] += 1
                continue
            d['fechas'].add(fecha)
            temp, hum = r.get('temperature_c'), r.get('humidity_pct')
            if temp is None or hum is None or not (0 <= temp <= 55 and 0 <= hum <= 100):
                d['fuera_rango'] += 1
                continue
            viento = r.get('wind_speed_kmh')
            if viento is None or not math.isfinite(viento) or viento < 0:
                d['viento_invalido'] += 1
                continue
            d['validas'].add(fecha)
    if desconocidas:
        raise ValueError(f'{desconocidas} lecturas de estaciones desconocidas.')
    # Intervalo común para poder comparar coberturas entre estaciones.
    fechas = pd.to_datetime(list(set().union(*(d['validas'] for d in datos.values()))), utc=True)
    rejilla = pd.date_range(fechas.min(), fechas.max(), freq=FRECUENCIA)
    filas = []
    for e in estaciones.itertuples():
        d = datos[e.station_id]
        validas = pd.DatetimeIndex(pd.to_datetime(list(d['validas']), utc=True))
        n = len(rejilla.intersection(validas))
        filas.append({'station_id': e.station_id, 'station_name': e.station_name,
                      'brutas': d['brutas'], 'duplicados': d['duplicados'],
                      'fuera_rango': d['fuera_rango'], 'viento_invalido': d['viento_invalido'],
                      'filas_con_nulos_originales': d['nulos'], 'validas': n,
                      'esperadas': len(rejilla), 'huecos': len(rejilla)-n,
                      'cobertura_pct': 100*n/len(rejilla)})
    return pd.DataFrame(filas)


def cargar_dataset(ruta, estaciones):
    df = pd.read_csv(ruta)
    obligatorias = {'station_id', 'timestamp', 'wind_speed_kmh', 'wind_direction_deg'}
    if obligatorias - set(df):
        raise ValueError(f'Faltan columnas: {sorted(obligatorias - set(df))}')
    if df.station_id.isna().any():
        raise ValueError('Hay identificadores de estación nulos.')
    df['timestamp'] = pd.to_datetime(df['timestamp'], utc=True, errors='coerce')
    if df.timestamp.isna().any():
        raise ValueError('Hay timestamps inválidos.')
    if not df.timestamp.eq(df.timestamp.dt.floor(FRECUENCIA)).all():
        raise ValueError('Hay timestamps fuera de la rejilla exacta de 5 minutos.')
    seleccion = estaciones[estaciones.station_name.isin(ESTACIONES)]
    if set(df.station_id.unique()) != set(seleccion.station_id):
        raise ValueError('El CSV no contiene exactamente las cinco estaciones acordadas.')
    # El catálogo es la fuente de verdad de los metadatos; no duplicarlos al unir.
    for c in seleccion.columns.difference(['station_id']):
        if c in df:
            referencia = df.station_id.map(seleccion.set_index('station_id')[c])
            presentes = df[c].notna()
            if c in ['latitude', 'longitude', 'elevation_m']:
                iguales = np.isclose(pd.to_numeric(df[c], errors='coerce'), referencia)
            else:
                iguales = df[c].eq(referencia)
            if (presentes & ~iguales).any():
                raise ValueError(f'Metadatos inconsistentes con el catálogo: {c}')
    df = df.drop(columns=[c for c in seleccion.columns if c != 'station_id' and c in df])
    df = df.merge(seleccion, on='station_id', how='left', validate='many_to_one')
    for c in VARIABLES + API:
        if c in df:
            df[c] = pd.to_numeric(df[c], errors='coerce').replace([np.inf, -np.inf], np.nan)
    # No se inventan valores de la variable objetivo.
    df.loc[df.wind_speed_kmh < 0, 'wind_speed_kmh'] = np.nan
    df.loc[~df.wind_direction_deg.between(0, 360), 'wind_direction_deg'] = np.nan
    if 'wind_direction_100m_deg' in df:
        df.loc[~df.wind_direction_100m_deg.between(0, 360), 'wind_direction_100m_deg'] = np.nan
    duplicados = int(df.duplicated(['station_id', 'timestamp']).sum())
    df = df.sort_values(['station_id', 'timestamp'], kind='stable').drop_duplicates(['station_id', 'timestamp'])
    df = df.reset_index(drop=True)
    df.attrs['duplicados_entrada'] = duplicados
    return df


def auditar_open_meteo(df):
    presentes = [c for c in API if c in df]
    informe = {'variables_presentes': presentes, 'variables_excluidas_del_modelo_base': presentes,
               'cobertura_completa_pct': None, 'coordenadas_distintas': None,
               'motivo_exclusion': 'Reanálisis histórico: disponibilidad operativa no demostrada.'}
    if not presentes:
        return informe
    informe['cobertura_completa_pct'] = float(df[presentes].notna().all(axis=1).mean()*100)
    if {'open_meteo_latitude', 'open_meteo_longitude'}.issubset(df):
        informe['coordenadas_distintas'] = int(len(df[['open_meteo_latitude','open_meteo_longitude']].dropna().drop_duplicates()))
        informe['coordenadas_por_estacion'] = {str(sid): int(len(g[['open_meteo_latitude','open_meteo_longitude']].dropna().drop_duplicates())) for sid, g in df.groupby('station_id')}
        if informe['coordenadas_distintas'] < df.station_id.nunique():
            informe['aviso_espacial'] = 'Open-Meteo no diferencia todas las estaciones; revisar el ETL.'
    if 'timestamp_open_meteo' in df:
        fecha = pd.to_datetime(df.timestamp_open_meteo, utc=True, errors='coerce')
        edad = (df.timestamp - fecha).dt.total_seconds()/60
        tiene_dato = df[presentes].notna().any(axis=1)
        informe['filas_api_sin_fecha'] = int((tiene_dato & fecha.isna()).sum())
        informe['filas_api_futuras'] = int((tiene_dato & edad.lt(0)).sum())
        informe['filas_api_mas_60min'] = int((tiene_dato & edad.gt(60)).sum())
        if any(informe[k] for k in ['filas_api_sin_fecha','filas_api_futuras','filas_api_mas_60min']):
            raise ValueError('Unión Open-Meteo inválida: revisar timestamps y tolerancia.')
    else:
        informe['aviso'] = 'No existe timestamp_open_meteo: no se puede auditar la antigüedad.'
    return informe


def regularizar_a_5_minutos(df):
    partes = []
    # Rejilla común para las cinco estaciones; incluye huecos en los extremos.
    rejilla = pd.date_range(df.timestamp.min(), df.timestamp.max(), freq=FRECUENCIA)
    for sid, grupo in df.groupby('station_id', sort=True):
        grupo = grupo.set_index('timestamp').copy()
        grupo['row_observed'] = 1
        regular = grupo.reindex(rejilla)
        regular.index.name = 'timestamp'
        regular['station_id'] = sid
        regular['row_observed'] = regular.row_observed.fillna(0).astype('int8')
        for c in ['station_name','latitude','longitude','elevation_m','district','code','is_active']:
            if c in grupo:
                regular[c] = grupo[c].iloc[0]
        partes.append(regular.reset_index())
    resultado = pd.concat(partes, ignore_index=True)
    resultado['is_gap_original'] = (resultado.row_observed == 0).astype('int8')
    return resultado.sort_values(['station_id','timestamp']).reset_index(drop=True)


def anadir_variables_ciclicas(df):
    hora = df.timestamp.dt.tz_convert('America/Aruba')
    angulo = 2*np.pi*(hora.dt.hour + hora.dt.minute/60)/24
    df['hour_sin'], df['hour_cos'] = np.sin(angulo), np.cos(angulo)
    angulo = np.deg2rad(df.wind_direction_deg)
    df['wind_direction_sin'], df['wind_direction_cos'] = np.sin(angulo), np.cos(angulo)
    if 'wind_direction_100m_deg' in df:
        angulo = np.deg2rad(df.wind_direction_100m_deg)
        df['wind_direction_100m_sin'], df['wind_direction_100m_cos'] = np.sin(angulo), np.cos(angulo)
    return df


def crear_lags_y_targets(df):
    grupo = df.groupby('station_id', sort=False).wind_speed_kmh
    for m in HORIZONTES_MIN:
        df[f'wind_speed_kmh_lag_{m}'] = grupo.shift(m//5)
        df[f'wind_speed_kmh_target_{m}'] = grupo.shift(-m//5)
    return df, LAGS, TARGETS


def preparar_dataset_modelado(df):
    regular = regularizar_a_5_minutos(df)
    calidad = regular.groupby('station_id').agg(esperadas=('row_observed','size'),
                                               observadas=('row_observed','sum'))
    calidad['huecos'] = calidad.esperadas - calidad.observadas
    calidad['cobertura_pct'] = 100*calidad.observadas/calidad.esperadas
    huecos = int(regular.is_gap_original.sum())
    regular, lags, targets = crear_lags_y_targets(anadir_variables_ciclicas(regular))
    obligatorias = ['wind_speed_kmh'] + lags + targets
    modelado = regular.dropna(subset=obligatorias).copy()
    # Comprobación exhaustiva: cada lag/target debe coincidir con la lectura
    # de la misma estación en la fecha exacta, no con la fila vecina.
    referencia = df.set_index(['station_id','timestamp']).wind_speed_kmh
    for m in HORIZONTES_MIN:
        for signo, col in [(-1, f'wind_speed_kmh_lag_{m}'), (1, f'wind_speed_kmh_target_{m}')]:
            claves = pd.MultiIndex.from_arrays([modelado.station_id, modelado.timestamp + pd.Timedelta(minutes=signo*m)])
            valores = referencia.reindex(claves).to_numpy()
            if not np.array_equal(modelado[col].to_numpy(), valores):
                raise ValueError(f'Comprobación temporal fallida: {col}')
    if modelado.empty or modelado.station_id.nunique() != df.station_id.nunique():
        raise ValueError('Dataset sin ventanas suficientes para alguna estación.')
    if modelado.duplicated(['station_id','timestamp']).any() or modelado[obligatorias].isna().any().any():
        raise ValueError('Dataset de modelado inválido.')
    calidad['filas_modelado'] = modelado.groupby('station_id').size()
    calidad['observadas_descartadas'] = calidad.observadas - calidad.filas_modelado
    resumen = {'filas_entrada_etl': len(df), 'numero_estaciones': int(df.station_id.nunique()),
               'duplicados_entrada_eliminados': df.attrs.get('duplicados_entrada',0),
               'filas_rejilla_5min': len(regular), 'huecos_insertados_como_nan': huecos,
               'filas_eliminadas_por_lags_targets': len(regular)-len(modelado),
               'observaciones_reales_descartadas': len(df)-len(modelado),
               'filas_dataset_modelado': len(modelado), 'target_principal': TARGET_PRINCIPAL,
               'lags': lags, 'targets': targets, 'verificacion_lags_targets': 'OK'}
    modelado = modelado.sort_values(['timestamp','station_id']).reset_index(drop=True)
    modelado.attrs['calidad_por_estacion'] = calidad.reset_index()
    return modelado, resumen


def division_cronologica_80_20(df_modelado):
    fechas = df_modelado.timestamp.drop_duplicates().sort_values().reset_index(drop=True)
    n = int(len(fechas)*0.8)
    if n < 1 or n == len(fechas):
        raise ValueError('No hay fechas suficientes para dividir el dataset.')
    corte = fechas.iloc[n-1]
    fin_train = corte - pd.Timedelta(minutes=MAX_HORIZONTE_MIN)
    train = df_modelado[df_modelado.timestamp <= fin_train].reset_index(drop=True)
    test = df_modelado[df_modelado.timestamp > corte].reset_index(drop=True)
    purgado = df_modelado[df_modelado.timestamp.between(fin_train, corte, inclusive='right')].reset_index(drop=True)
    if train.empty or test.empty or train.timestamp.max()+pd.Timedelta(minutes=20) >= test.timestamp.min():
        raise ValueError('Corte temporal no válido.')
    return train, test, purgado, corte, fin_train


class CVTemporal:
    """TimeSeriesSplit sobre instantes únicos, convertido a índices de filas.
    Compatible con cv.split(X) y GridSearchCV; usar el train en su orden original.
    """
    def __init__(self, train):
        self.fechas = train.timestamp.reset_index(drop=True)
        self.gap = 4 * train.station_id.nunique()
        self.n_splits = N_SPLITS
        self.unicas = self.fechas.drop_duplicates().sort_values().reset_index(drop=True)
        self.cv = TimeSeriesSplit(n_splits=N_SPLITS, gap=4)

    def get_n_splits(self, X=None, y=None, groups=None):
        return self.n_splits

    def split(self, X, y=None, groups=None):
        if len(X) != len(self.fechas):
            raise ValueError('La CV debe recibir el mismo train y el mismo orden de filas.')
        if not self.fechas.is_monotonic_increasing:
            raise ValueError('Ordenar train por timestamp y station_id antes de CV.')
        for it, iv in self.cv.split(self.unicas):
            inicio_val = self.unicas.iloc[iv[0]]
            fin_val = self.unicas.iloc[iv[-1]]
            fin_train = self.unicas.iloc[it[-1]]
            idx_val = np.flatnonzero(self.fechas.between(inicio_val, fin_val))
            # Exigir también al menos 20 filas de margen, aunque falten estaciones.
            limite = idx_val[0] - self.gap
            if limite <= 0:
                raise ValueError('Train insuficiente para el gap de CV.')
            if limite < len(self.fechas):
                fin_train = min(fin_train, self.fechas.iloc[limite] - pd.Timedelta(nanoseconds=1))
            idx_train = np.flatnonzero(self.fechas <= fin_train)
            if not len(idx_train) or self.fechas.iloc[idx_train[-1]] + pd.Timedelta(minutes=20) >= inicio_val:
                raise ValueError('Fold con fuga temporal o sin entrenamiento.')
            yield idx_train, idx_val


def crear_time_series_split(train):
    cv = CVTemporal(train)
    tamano = cv.cv.test_size or len(cv.unicas)//(N_SPLITS+1)
    return cv, int(cv.gap), int(tamano)


def calcular_metricas(y_true, y_pred):
    return {'MAE': float(mean_absolute_error(y_true,y_pred)),
            'RMSE': float(np.sqrt(mean_squared_error(y_true,y_pred))),
            'R2': float(r2_score(y_true,y_pred))}


def evaluar_baselines_cv(train, cv):
    filas = []
    for fold, (it, iv) in enumerate(cv.split(train),1):
        a, b = train.iloc[it], train.iloc[iv]
        dummy = DummyRegressor(strategy='mean').fit(np.zeros((len(a),1)), a[TARGET_PRINCIPAL])
        for nombre, pred in [('DummyMedia',dummy.predict(np.zeros((len(b),1)))), ('Persistencia',b.wind_speed_kmh)]:
            filas.append({'fold':fold,'baseline':nombre,'n_train':len(a),'n_validacion':len(b),
                          'train_end':a.timestamp.max(),'validacion_start':b.timestamp.min(),
                          'validacion_end':b.timestamp.max(),'gap_filas_real':int(iv[0]-it[-1]-1),
                          **calcular_metricas(b[TARGET_PRINCIPAL],pred)})
    return pd.DataFrame(filas)


def resumir_cv(resultados_cv):
    resumen = resultados_cv.groupby('baseline')[['MAE','RMSE','R2']].agg(['mean','std']).reset_index()
    resumen.columns = ['baseline' if c[0]=='baseline' else f'{c[0]}_{c[1]}' for c in resumen.columns]
    return resumen


def evaluar_baselines_test(train, test):
    dummy = DummyRegressor(strategy='mean').fit(np.zeros((len(train),1)),train[TARGET_PRINCIPAL])
    return pd.DataFrame([{'baseline':nombre,'n_train':len(train),'n_test':len(test),
                          **calcular_metricas(test[TARGET_PRINCIPAL],pred)}
                         for nombre,pred in [('DummyMedia',dummy.predict(np.zeros((len(test),1)))),
                                             ('Persistencia',test.wind_speed_kmh)]])


def guardar_json(ruta, datos):
    ruta.write_text(json.dumps(datos, ensure_ascii=False, indent=2, default=str), encoding='utf-8')


def huella(ruta):
    h = hashlib.sha256()
    with open(ruta,'rb') as f:
        for bloque in iter(lambda:f.read(1024*1024),b''):
            h.update(bloque)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser(description='Dataset de modelado y baselines de Meteoguess')
    p.add_argument('--input', default='datos_salida/aruba_mix_renovable.csv')
    p.add_argument('--stations', default='aruba_stations.json')
    p.add_argument('--audit-readings', help='JSON o ZIP original para auditar las doce estaciones')
    p.add_argument('--output-dir', default='datos_modelado')
    args = p.parse_args()
    salida = Path(args.output_dir)
    salida.mkdir(parents=True,exist_ok=True)
    estaciones = cargar_estaciones(args.stations)
    espacial = auditoria_espacial(estaciones)
    if args.audit_readings:
        calidad = auditoria_lecturas(args.audit_readings, estaciones)
        espacial = espacial.merge(calidad,on=['station_id','station_name'],validate='one_to_one')
    espacial.to_csv(salida/'auditoria_estaciones.csv',index=False)
    if not espacial['dentro_radio_4_5_km'].all():
        raise ValueError('Revisar la selección: alguna estación queda fuera del radio propuesto.')
    if args.audit_readings and not espacial.loc[espacial.seleccionada, 'cobertura_pct'].ge(COBERTURA_MIN_PCT).all():
        raise ValueError('Revisar la selección: cobertura inferior al mínimo propuesto del 95 %.')
    todos = list(estaciones.itertuples())
    elegidos = [e for e in todos if e.station_name in ESTACIONES]
    cobertura_sin_una = {e.station_name: round(max(min(distancia_km(a,b) for b in elegidos if b.station_id != e.station_id) for a in todos),3) for e in elegidos}
    df = cargar_dataset(args.input, estaciones)
    local = df.timestamp.dt.tz_convert('America/Aruba')
    agosto = df.loc[local.between(pd.Timestamp('2026-08-01',tz='America/Aruba'),pd.Timestamp('2026-09-01',tz='America/Aruba'),inclusive='left')]
    agosto_por_estacion = agosto.groupby('station_name').size().to_dict()
    informe_api = auditar_open_meteo(df)
    modelado, resumen = preparar_dataset_modelado(df)
    calidad = modelado.attrs.pop('calidad_por_estacion')
    calidad.to_csv(salida/'calidad_modelado_por_estacion.csv',index=False)
    train,test,purgado,corte,fin_train = division_cronologica_80_20(modelado)
    cv,gap,tamano = crear_time_series_split(train)
    folds = evaluar_baselines_cv(train,cv)
    resumen_cv = resumir_cv(folds)
    test_baselines = evaluar_baselines_test(train,test)
    for nombre,tabla in [('aruba_dataset_modelado',modelado),('aruba_train_modelado',train),
                         ('aruba_test_modelado',test),('aruba_purgado_80_20',purgado),
                         ('baselines_cv_folds',folds),('baselines_cv_resumen',resumen_cv),
                         ('baselines_test',test_baselines)]:
        tabla.to_csv(salida/f'{nombre}.csv',index=False)
    # Lista positiva de características: nunca incluir targets ni metadatos de API
    # por accidente. Open-Meteo se conserva para el experimento separado de Esteban.
    candidatas = ['station_id'] + [c for c in VARIABLES if c!='wind_direction_deg'] + LAGS + [
        'hour_sin','hour_cos','wind_direction_sin','wind_direction_cos','latitude','longitude','elevation_m']
    features = [c for c in candidatas if c in modelado]
    externas = [c for c in API if c in modelado and c!='wind_direction_100m_deg'] + [
        c for c in ['wind_direction_100m_sin','wind_direction_100m_cos'] if c in modelado]
    guardar_json(salida/'handoff_modelado.json',{'target_principal':TARGET_PRINCIPAL,
        'variable_persistencia':COLUMNA_PERSISTENCIA,'features_base':features,
        'features_api_experimento_no_operativo':externas,
        'columnas_que_NO_deben_entrar_en_X':[c for c in modelado if c not in features],
        'orden_train':'timestamp, station_id','cv':'crear_time_series_split(train)[0]',
        'variables_ciclicas_creadas':[c for c in modelado if c.endswith(('_sin','_cos'))],
        'nota':'Usar lista positiva. Las características externas históricas son solo exploratorias.'})
    resumen.update({'corte_80_20':str(corte),'fin_train_tras_embargo':str(fin_train),
                    'inicio_test':str(test.timestamp.min()),'filas_train':len(train),'filas_test':len(test),
                    'filas_purgadas_en_corte':len(purgado),'gap_cv_filas_minimo':gap,
                    'n_splits_cv':N_SPLITS,'test_size_cv_instantes':tamano,
                    'cobertura_minima_propuesta_pct':COBERTURA_MIN_PCT,'radio_cobertura_propuesto_km':RADIO_MAX_KM,
                    'max_distancia_estacion_descartada_km':float(espacial.distancia_km.max()),
                    'radio_km_al_quitar_una_estacion':cobertura_sin_una,
                    'agosto_2026_local_filas':len(agosto),'agosto_2026_local_por_estacion':agosto_por_estacion,
                    'api':informe_api,'nulos_modelado':modelado.isna().sum().to_dict(),
                    'archivo_entrada':str(args.input),'sha256_entrada':huella(args.input),
                    'sha256_estaciones':huella(args.stations),'versiones':{'python':platform.python_version(),
                        'pandas':pd.__version__,'numpy':np.__version__,'scikit-learn':sklearn.__version__}})
    if args.audit_readings:
        resumen['sha256_lecturas_originales'] = huella(args.audit_readings)
    guardar_json(salida/'resumen_modelado.json',resumen)
    print(json.dumps({k:v for k,v in resumen.items() if k not in ['nulos_modelado']},ensure_ascii=False,indent=2,default=str))
    print('\nBaselines CV:\n',resumen_cv.to_string(index=False))
    print('\nBaselines test:\n',test_baselines.to_string(index=False))
    print('\nArchivos guardados en',salida)


if __name__ == '__main__':
    main()

    main()
