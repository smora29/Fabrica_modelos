"""
Nodos de la capa backtesting
"""
from typing import Dict, Any, List, Tuple

import pandas as pd
import logging
import os
import sys
import numpy as np
from IPython.display import display

from datetime import datetime
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    confusion_matrix, 
    precision_score, 
    recall_score, 
    f1_score, 
    roc_auc_score, 
    cohen_kappa_score, 
    matthews_corrcoef, 
    classification_report
)
from sklearn.calibration import calibration_curve

#os.chdir("/home/sagemaker-user/data-bbog-integration-fabrica-personas/")
import data_bbog_integration_fabrica_personas.pipelines.raw.nodes as raw
import data_bbog_integration_fabrica_personas.pipelines.intermediate.nodes as interm
import data_bbog_integration_fabrica_personas.pipelines.primary.nodes as prim
import data_bbog_integration_fabrica_personas.pipelines.feature.nodes as feature
import data_bbog_integration_fabrica_personas.pipelines.model_selection.nodes as ms
import data_bbog_integration_fabrica_personas.pipelines.model_output.nodes as mo


logging.basicConfig()
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

### funciones axuliliares para cargar la data
# funciones auxiliares:
# Python function that loads a parquet from a path
def load_parquet(path):
    return pd.read_parquet(path)

# Python function that loads csv from a path
def load_csv(path):
    return pd.read_csv(path)

## modelo de pronosticos de contactabilidad
def create_curve_backtesting(output,n):
    """
    Toma la base de datos de los pronosticos y modela la contactabilidad bajo cierto niveles de contactabilidad

    Parameters
    ----------
    output: pd.DataFrame
        pd.DataFrame de los pronosticos junto con sus probabilidades de certeza
    n: np.int
        np.int asociado al numero total de la base de datos
    Returns
    -------
        pd.DataFrame de los id sobre los cuales deberia contactarse segun el limite  maximo de contactos 
    """
    # niveles de contactabilidad
    n_tops = [10000,25000]+list(range(40000,220000,20000))+[0.1,0.2,0.3]
    output2 = output.sort_values(by = 'y_pred_proba', ascending= False)
    output_vp1 = pd.DataFrame()
    for i in n_tops:
        j = i
        if i <= 1:
           j = int(n*i)
        output_temp = output2.iloc[:j]
        output_temp = output_temp[['hashvalue1']].rename(columns = {'hashvalue1':i})
        output_vp1 = pd.concat([output_vp1,output_temp], axis = 1)
    output_vp1.index = range(output_vp1.shape[0])
    return output_vp1


#1. Procesamiento de data
def prepare_data_pd(
    feature_selected_list: pd.DataFrame,
    info_save_select: Any,  # Dic con artefactos
    params: Dict[str, Any]):
    """
    Prepara los datos para realizar el backtesting y calcula las predicciones del modelo.

    Parameters
    ----------
    feature_selected_list: pd.DataFrame
        Lista de características seleccionadas para el modelo.
    info_save_select: Any
        Pickle con toda la informacion del modelo.
    params: Dict[str, Any]
        Diccionario de parámetros utilizados en el proceso de preparación de datos.

    Returns
    -------
    Pickle que contiene por mes:
        pd.DataFrame
            DataFrame final que incluye id, las variables escaladas.
        pd.DataFrame
            DataFrame con las predicciones realizadas
    """
    save_backtest = {}
    reads_df = params['rutas_inputs']
    method_backtesting = params['n_obs_backtesting']
    ids = params['id']
    if method_backtesting ==  'all':
        logger.info(f"Se hara el backtesting sobre todos los pronosticos")
        params['n_obs_filter'] = 1   
    elif isinstance(method_backtesting, (float,int, np.float64,np.float32)):
        if method_backtesting <=1:
            logger.info(f"Se hara el backtesting sobre el {np.round(method_backtesting*100,4)}% de los datos")
        else:
            logger.info(f"Se hara el backtesting sobre {method_backtesting} datos")
        params['n_obs_filter'] = method_backtesting
    else:
        msg = params['n_obs_filter']
        if msg <=1:
            logger.info(f"Por default se hara el backtesting sobre el {np.round(msg*100,4)}% de los datos")
        else:
            logger.info(f"Por default se hara el backtesting sobre el {msg} datos")

    for t,df_temp in reads_df:
        logger.info(f"Data con rezago t-{t}")
        logger.info(f"Ruta: {df_temp}")
        df_temp = load_parquet(df_temp)
        try:
            df_temp = df_temp.to_pandas()
        except:
            pass
        save_backtest[t] = {}
        paso13,base_calificada = mo.pre_calificar_base(df_temp,feature_selected_list,info_save_select,params)
        save_backtest[t]['contactabilidad'] = create_curve_backtesting(base_calificada,paso13.shape[0])
        save_backtest[t]['prediccion'] = base_calificada
        save_backtest[t]['prepare_data'] = paso13
        logger.info(f"------------------------------------------------------------------------------------")
    logger.info(f"Iniciamos el proceso de combinacion de pronosticos...")
    all_real = pd.DataFrame()
    all_probs = pd.DataFrame()
    if 'Combined' in save_backtest.keys():
        del save_backtest['Combined']
        
    rezagos = list(save_backtest.keys())
    cantidad_pronosticos_true = []
    for t in rezagos:
        realizar_predicciones_pd = save_backtest[t]['prediccion']
        realizar_predicciones_pd = realizar_predicciones_pd.set_index(ids)
        cantidad_pronosticos_true.append(realizar_predicciones_pd['y_pred'].sum())
        for col in ['y_pred_proba']:
            realizar_predicciones_pd_col = realizar_predicciones_pd[[col]]
            if t == rezagos[0]:
                realizar_predicciones_pd_col.columns = [i+"_"+str(int(t)) for i in realizar_predicciones_pd_col.columns]
                all_probs = realizar_predicciones_pd_col.copy()
            else:
                realizar_predicciones_pd_col.columns = [i+"_"+str(int(t)) for i in realizar_predicciones_pd_col.columns]
                all_probs =  pd.concat([all_probs,realizar_predicciones_pd_col], axis = 1)
    # combinando los resultados finales
    all_probs = all_probs.reset_index().set_index([ids]).fillna(0).max(axis = 1)
    all_probs = all_probs.to_frame().sort_values(by = 0, ascending = False)
    realizar_predicciones_window = all_probs.reset_index().rename(columns={0:'y_pred_proba'})
    realizar_predicciones_window['y_pred'] = 0
    ## numero de obs a seleccionar
    limit_ = np.min(cantidad_pronosticos_true)
    ## pronosticando los 'limit_' mas probables 
    realizar_predicciones_window.loc[:limit_,'y_pred'] = 1
    realizar_predicciones_window = realizar_predicciones_window[realizar_predicciones_window['y_pred'] == 1]
    # guardandando la data
    logger.info(f"Guardando la combinacion de pronosticos...")
    t = 'Combined'
    save_backtest[t] = {}
    save_backtest[t]['contactabilidad'] = create_curve_backtesting(realizar_predicciones_window,paso13.shape[0])
    save_backtest[t]['prediccion'] = realizar_predicciones_window
    save_backtest[t]['prepare_data'] = None
    return save_backtest

## Funcion Aux para calculo de deciles
def deciles_func(predicciones_pd,number= 10):
    """
    Calcula de los deciles del array que reciba
    Parameters
    ----------
    predicciones_pd : pd.DataFrame
        Serie sobre la cual se calcularan los deciles

    Returns
    -------
    np.Array
        Vector con los deciles respectivos a la base de datos
    """ 
    # Verificar el número de valores únicos
    logger.info("Calculando deciles a partir de las probabilidades predichas...")

    y_proba = predicciones_pd.copy()
    num_unique = pd.Series(y_proba).nunique()
    # Usar pd.qcut con duplicates='drop'
    try:
        exito = False
        for value in range(10,2,-1):
            corte = min(num_unique, number)
            try:
                try:
                    deciles = pd.qcut(y_proba, corte, labels=False) + 1
                    exito = True
                except:
                    deciles = pd.qcut(y_proba, corte, labels=False, duplicates='drop') + 1
                    exito = True
            except ValueError as e:
                print(f"Error: {e}")
                deciles = pd.Series([1] * len(y_proba))  # Asignar un valor predeterminado si ocurre un error
            finally:
                if exito == True:
                    break
    except:
        try:
            deciles = pd.cut(y_proba, bins=number, labels=False) + 1
        except ValueError as e:
            print(f"Error: {e}")
            deciles = pd.Series([1] * len(y_proba))

    n_deciles_temp = len(set(deciles))
    logger.info(f"Cantidad de Deciles {n_deciles_temp}")
    return deciles
    
#2. curzar predicciones y generar la curva de backtesting
### funciones auxiliares:
## Graficas de las metricas en un solo mes o un solo corte
def graficar_backtesting(contactabilidad,t):
    """
    Funcion que me genera grafico de Aciertos vs % Aciertos x Cliente y Aciertos vs % Aciertos

    params
    ------------------------------------------------------
    contactabilidad:
        pd.DataFrame con los las variables: 
            Modelo: Identificar algoritmos
            Aciertos, % Aciertos x Cliente, % Aciertos, N resultados tecnicos del modelo en un backtesting 
    t:
      np.inf asociado al rezago o corte del mes input usado para generar el pronositco.

    return
    ------------------------------------------------------
    None
    """
    for tipo in contactabilidad['Tipo'].unique():
        contactabilidad_filt = contactabilidad[contactabilidad['Tipo']== tipo]
        title = f'Data t-{t}.Tipo: {tipo}.'
        for graficos in [['Aciertos','% Aciertos x Cliente'],['Aciertos','% Aciertos']]:
            plt.figure(figsize=(15,5))
            plt.style.use('ggplot')
            ax1 = plt.subplot(1, 1, 1)
            ax1.set_title(title,fontsize=15)#+": " +save_str)
            ax1.set_xlabel("Miles de Clientes",fontsize=15)
            for f,eje in enumerate(graficos, start = 1):
                x_ticks = contactabilidad_filt['N']
                ejecutar = False
                if all(contactabilidad_filt[eje].isnull())==False:
                    if f == 2:
                        ax1 = ax1.twinx()
                    sns.scatterplot(data=contactabilidad_filt, x='N', y=eje, c = 'black', ax = ax1 )
                    lineplot = sns.lineplot(data=contactabilidad_filt, x='N', y=eje, hue='Modelo', ax = ax1)
                    ax1.set_ylabel(eje,fontsize=15)
                    if f == 1:
                        #ax1.set_yticks(contactabilidad_filt[eje].dropna(),contactabilidad_filt[eje].dropna().astype(int),fontsize=9,rotation=0)
                        handles, labels = lineplot.get_legend_handles_labels()
                        plt.legend().set_visible(False)
                        y_ticks = ax1.get_yticks()
                    if f == 2:
                        ax1.set_xticks(x_ticks.dropna().tolist(), ((x_ticks/1000).dropna().astype(int)).tolist(),fontsize=9,rotation=15)
                        #ax1.set_yticks(contactabilidad_filt[eje].dropna(),contactabilidad_filt[eje].dropna().round(2),fontsize=9,rotation=0)
                        if ejecutar == True:
                            handles, labels = lineplot.get_legend_handles_labels()
                else:
                    if f == 1:
                        ejecutar = True
                            
            #handles, labels = ax1.get_legend_handles_labels()  # Obtener los handles y labels
            ax1.legend(handles, labels, title='Modelo')  # asegura que los legends sean iguales en cada grafico
            plt.tight_layout()
            plt.show()

## Graficas de todas las curvas para todos los cortes
def plotear_curvas_rezago(data_process):
    """
    Funcion que me genera grafico de Aciertos vs % Aciertos x Cliente y Aciertos vs % Aciertos

    params
    ------------------------------------------------------
    data_process:
        Pickle que contiene en cada key el mes de rezago usado para pronosticar un corte de mes especifico.
            Adicionalmente, el cada llave del diccionario contiene un dataframe con las metricas o resultados del backtesting
    return
    ------------------------------------------------------
    None
    """
    for t in data_process.keys():
        contactabilidad = data_process[t]['contactabilidad_curva']
        contactabilidad = contactabilidad.loc[contactabilidad.select_dtypes(exclude=['object']).dropna(how= 'all').index.tolist()]
        graficar_backtesting(contactabilidad,t)
        logger.info(f"---------------------------------------------------")

# crear las metricas y hacer los plot de las curvas del backtesting
def generar_curvas(data_process,master_real,parametros):
    """
    Funcion que me genera las metricas de Aciertos vs % Aciertos x Cliente y Aciertos vs % Aciertos junto con el insumo para el modelo 360.

    params
    ------------------------------------------------------
    data_process:
        Pickle que contiene los pronosticos en cada cada key del diccionario. Entendiendo que cada key es un mes de rezago.

    master_real:
        pd.DataFrame que contiene los resultados reales del mes de corte que se evalua
        
    parametros:
        Dict
    
    return
    ------------------------------------------------------
    Pickle que contiene las metricas de Aciertos vs % Aciertos x Cliente y Aciertos vs % Aciertos en cada cada key del diccionario en la ubicacion:

        res = generar_curvas(data_process,master_real,parametros)
        t = list(res.keys())[0] # algun rezago
        res[t]['contactabilidad_curva']
    """
    id_col = parametros['id']
    apertura_variable = parametros['variable_apertura']
    produc_name = apertura_variable.split("_")[0]
    
    for t in data_process.keys():
        logger.info(f'Iniciando Rezago t-{t}..')
        contactabilidad = data_process[t]['contactabilidad']
        bh_model = pd.DataFrame() # best human model
        names_loop = ['ID','Freq Producto']
        all_filt_res = []
        for pos,producto in enumerate([parametros['target']+"_N",parametros['target']]):
            logger.info(f'Iniciando {names_loop[pos]}....')
            for filt in contactabilidad.columns:
                n_backtest_fab = contactabilidad[[filt]].rename(columns = {filt:id_col}).replace('',np.nan).dropna()
                tipo_id = n_backtest_fab[id_col].str[:2].unique()
                y_real_copy = master_real[master_real[apertura_variable]==1].copy()
                y_real_copy = y_real_copy[[id_col,apertura_variable]].copy() #apertura_variable.split("_")[0]+"_cant"
                n_backtest = n_backtest_fab[[id_col]]
                if filt == contactabilidad.columns[-1]:
                    logger.info(f"Tipo de Hashvalue1: {tipo_id}")
                if bh_model.shape[0] != 0:
                    ml_filt = bh_model.iloc[:n_backtest.shape[0]]
                    ml_filt = ml_filt[[id_col]]
                else:
                    ml_filt = pd.DataFrame()
                all_tp = 0
                if producto[-2:] == "_N":
                    all_tp = y_real_copy.shape[0]
                else:
                    y_real_copy = y_real_copy.groupby(id_col).sum().reset_index()
                    all_tp = y_real_copy[id_col].sum()
                orden = ['Fabrica '+produc_name,'Best Human Model']
                for tt,n_backtest in enumerate([n_backtest_fab,ml_filt]):
                    lista_result = []
                    if n_backtest.shape[0] != 0:
                        n_backtest_all = pd.merge(n_backtest,y_real_copy, on = id_col, how = 'left').fillna(0)
                        tp = n_backtest_all[apertura_variable].sum()
                        n_shape = n_backtest_all.shape[0]
                    else:
                        tp = None
                        n_shape = None
                        filt = None
                    try:
                        metric = np.round(100*tp/n_shape,4)
                    except:
                        metric = None
                    try:
                        metric2 = np.round(100*tp/all_tp,4)
                    except:
                        metric2 = None
                    lista_result.append(tp)
                    lista_result.append(n_shape)
                    lista_result.append(filt)
                    lista_result.append(metric)
                    lista_result.append(metric2)
                    lista_result.append(orden[tt])
                    lista_result.append(names_loop[pos])
                    all_filt_res.append(lista_result)
        df_temp = pd.DataFrame(all_filt_res, columns = ["Aciertos","N","COLUMN","% Aciertos x Cliente","% Aciertos","Modelo","Tipo"])
        data_process[t]['contactabilidad_curva'] = df_temp
        # modelo 360
        df_temp = df_temp[['N','Aciertos','Modelo']]
        df_temp = df_temp[df_temp['Modelo'] == 'Fabrica '+produc_name]
        df_temp = df_temp.drop(['Modelo'], axis = 1)
        df_temp.index = range(df_temp.shape[0])
        df_temp['pend'] = df_temp['Aciertos'].diff()/df_temp['N'].diff()
        df_temp['Aceleracion'] = deciles_func(df_temp['pend'], 5)
        df_temp.loc[0,'Aceleracion'] = df_temp.loc[1,'Aceleracion']
        data_process[t]['modelo_360'] = df_temp

    plotear_curvas_rezago(data_process)
    return data_process

def combinar_predicciones_reales(
    save_backtesting: Any,
    info_save_select: Any,  # Dic con artefactos
    params: Dict[str, Any]):
    """
    Toma las predicciones dadas, calcula los deciles basándose en las probabilidades predichas, y junta la variable de interes real en el dataset de pronosticos. Adicionalmente guarda y ejecuta los insumos resultados del backtesting necesarios para el modelo 360.
    Ademas 'n' representa la cantidad de observaciones donde no se tiene referencia de los datos y por ende no es medible

    Parameters
    ----------
    save_backtesting : Pickle
        Contiene la data para las predicciones y los pronosticos.
    modelo_entrenado : Any
        Modelo ya entrenado que se utilizará para predecir.
    params : Dict[str, Any]
        Diccionario de parámetros que incluye el id y la variable objetivo.

    Returns
    -------
    Pickle
        Pickle que contiene por mes toda la informacion respectiva.
    """
    # Parámetros
    id_col = params['id']
    target_real = params['variable_apertura']
    ids = params['id'] # identificacion deseada al concatenar datos
    llave_name = info_save_select['modelo_produccion']['model_name']+","+info_save_select['modelo_produccion']['name_model']
    # Ajustes data real
    ruta_data_real = params['ruta_output']
    logger.info(f"Cargando la base de datos con los resultados reales...")
    logger.info(f"{ruta_data_real}")
    df2 = load_parquet(ruta_data_real)
    try:
        df2 = df2.to_pandas()
    except:
        pass
    df3 = df2.reset_index()
    save_backtesting_temp = save_backtesting.copy()
    logger.info("Iniciando el cruce de informacion entre los pronosticos y los resultados reales")
    for t in save_backtesting_temp.keys():
        realizar_predicciones_pd = save_backtesting_temp[t]['prediccion']
        hashvalue1 = realizar_predicciones_pd[id_col]
        # Metrica de calidad de datos
        df4 = df3[df3[id_col].isin(list(set(hashvalue1.tolist())))]
        n = df3.shape[0] - df4.shape[0]
        logger.info(f"Encontramos {n} personas con pronostico y sin la apertura real. Datos con el rezago: {t}")
        try:
            df4 = df4.rename(columns = {target_real:'y_real'})
        except:
            pass
        df5 = df4[[id_col,'y_real']]
        realizar_predicciones_pd = pd.merge(realizar_predicciones_pd,df5, on = ids, how = 'left')
        display(realizar_predicciones_pd.head())
        realizar_predicciones_pd['model_name'] = llave_name
        # Calcular la curva de calibración
        logger.info(f"Calculamos los insumos para tener la curva de calibracion del modelo para el rezago {t}...")
        realizar_predicciones_pd1 = realizar_predicciones_pd[~realizar_predicciones_pd['y_real'].isnull()]
        if realizar_predicciones_pd1['y_pred_proba'].max() > 1:
            prob_true, prob_pred = calibration_curve(realizar_predicciones_pd1['y_real'], realizar_predicciones_pd1['y_pred_proba']/100, n_bins=10)
        else:
            prob_true, prob_pred = calibration_curve(realizar_predicciones_pd1['y_real'], realizar_predicciones_pd1['y_pred_proba'], n_bins=10)
        deciles = deciles_func(realizar_predicciones_pd['y_pred_proba'])
        realizar_predicciones_pd['decil_apertura'] = deciles
        realizar_predicciones_pd = realizar_predicciones_pd[[ids,'y_real','y_pred','y_pred_proba','decil_apertura','model_name']]
        if 'prepare_data' in save_backtesting_temp.keys():
            del save_backtesting_temp[t]['prepare_data']
        logger.info(f"Guardamos los resultados para el rezago {t}...")
        save_backtesting_temp[t]['prediccion'] = realizar_predicciones_pd
        save_backtesting_temp[t]['n_observables'] = n

        save_backtesting_temp[t]['prob_true'] = prob_true
        save_backtesting_temp[t]['prob_pred'] = prob_pred
        logger.info(f"------------------------------------------------------------------------------------")

    save_backtesting_temp = generar_curvas(save_backtesting_temp,df2,params)
    return save_backtesting_temp

#3. Calcular metricas
# funcion axuiliar para ejecutar por mes
def generate_metrics_pd(df: pd.DataFrame,n,params: Dict[str, Any], msg) -> pd.DataFrame:
    """
    Evalúa las predicciones de clasificación binaria de un DataFrame y retorna un DataFrame con varias métricas.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame con las columnas ['hashvalue1', 'y_real', 'y_pred'].
    params : Dict[str, Any]
        Diccionario que contiene el nombre del modelo, tipo de modelo y nombre del conjunto de datos.

    Returns
    -------
    pd.DataFrame
        DataFrame con las métricas de evaluación y la marca de tiempo en minutos, con valores formateados a 4 decimales.
    """
    # Parámetros
    model_name = params['target'].split("_")[0].upper()
    model_type = df['model_name'].iloc[0]    
    dataset_name = params["dataset_name"]
    top_n = params["n_obs_filter"]
    if top_n <=1:
        top_n = int(df.shape[0]*top_n)
    else:
        top_n = top_n
    logger.info(f"N_top: {top_n}")
    try:
        ms.generate_plots(df,10,"Data Backtesting: "+str(msg))
    except:
        pass
    # extraigo las etiquetas de predicciones reales que no se conocen
    filtered__without_real = df[df['y_real'].isna()]
    no_medible = filtered__without_real['y_pred'].value_counts().to_dict() 
    key_map = {0: 'No medible 0', 1: 'No medible 1'}
    no_medible = {key_map[k]: v for k, v in no_medible.items()}
    no_medible1 = {k + " %": np.round(100* v/df.shape[0],4) for k, v in no_medible.items()}
    no_medible = no_medible | no_medible1 | {'Pronosticos sin el hashvalue en la data real':n}
    logger.info("Escenarios no medibles: {:<50}{}".format('', no_medible))
    # Extraer las etiquetas reales y las predicciones del DataFrame
    filtered_df = df.dropna(subset=['y_real'])
    y = filtered_df['y_real']
    y_pred = filtered_df['y_pred']

    ## backtesting
    try:
        backtest_metric = ms.backtesting_top_probabilities(filtered_df['y_real'].values,filtered_df['y_pred_proba'].values, top_n)*100
    except:
        backtest_metric = None
    
    # Obtener la marca de tiempo actual en minutos
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M")
    logger.info(f"Marca de tiempo actual: {timestamp}")

    # Calcular la matriz de confusión y desglosar sus componentes
    tn, fp, fn, tp = confusion_matrix(y, y_pred).ravel()
    logger.info(f"Matriz de confusión calculada: TN={tn}, FP={fp}, FN={fn}, TP={tp}")
    logger.info(f"Metricas calculadas en %")
    # Calcular las métricas generales
    overall_metrics = {
        'backtest_metric_ntop':backtest_metric, # ya esta por 100
        'N_top':top_n,
        'accuracy': 100* ((tp + tn) / (tp + tn + fp + fn)),
        'precision': 100* precision_score(y, y_pred),
        'recall': 100* recall_score(y, y_pred),
        'f1-score': 100* f1_score(y, y_pred),
        'True positives': tp,
        'False negatives': fn,
        'True negatives': tn,
        'False positives': fp,
        'roc_auc': 100* roc_auc_score(y, y_pred),
        'cohen_kappa':100*  cohen_kappa_score(y, y_pred),
        'matthews_corrcoef': 100* matthews_corrcoef(y, y_pred),
    }
    overall_metrics = no_medible | overall_metrics
    logger.info("Métricas generales calculadas")
    # Formatear los valores numéricos a 4 decimales
    # overall_metrics = {k: f"{v:.4f}" if isinstance(v, (float, np.float64)) else v for k, v in overall_metrics.items()}

    # Formatear los valores numéricos a 4 decimales sin convertir a string
    overall_metrics = {k: round(v, 4) if isinstance(v, (float, np.float64)) else v for k, v in overall_metrics.items()}
    
    logger.info(f"Metrica de Backtesting con los filtros mas probables: {overall_metrics['backtest_metric_ntop']}")
    # Crear un DataFrame con las métricas generales
    overall_df = pd.DataFrame([{
        'timestamp': timestamp,
        'model_name': model_name,
        'model_type': model_type,
        'dataset_name': dataset_name,
        'metric_name': metric,
        'metric_type': 'overall metric',
        'class_name': 'overall',
        'value': value
    } for metric, value in overall_metrics.items()])

    # Generar el reporte de clasificación
    report = classification_report(y, y_pred, output_dict=True)
    logger.info("Reporte de clasificación generado")

    # Crear un DataFrame con las métricas por clase
    class_df = pd.DataFrame([{
        'timestamp': timestamp,
        'model_name': model_name,
        'model_type': model_type,
        'dataset_name': dataset_name,
        'metric_name': metric,
        'metric_type': 'class metric',
        'class_name': class_name,
        'value': round(value * 100, 4) if metric != 'support' and isinstance(value, (float, np.float64)) else value
        # 'value': f"{value * 100:.4f}" if metric != 'support' and isinstance(value, (float, np.float64)) else f"{value:.0f}"
    } for class_name, metrics in report.items()
    if class_name not in ['accuracy', 'macro avg', 'weighted avg']
    for metric, value in metrics.items()])

    # Combinar las métricas generales y las métricas por clase
    combined_df = pd.concat([overall_df, class_df], ignore_index=True)

    # Reordenar las columnas para que la columna de timestamp esté al inicio
    column_order = ['timestamp'] + [col for col in combined_df.columns if col != 'timestamp']
    
    result_df = combined_df[column_order]
    

    # Registrar la finalización del proceso de evaluación
    logger.info(f"Evaluación completada. Dimensión del DataFrame resultante: {result_df.shape}")
    return result_df

#3. Calcular metricas: funcion para ejecutar todos los meses
def generate_metrics_all(save_backtesting_temp: Any,parametros: Dict[str, Any]):
    for t in save_backtesting_temp.keys():
        logger.info(f"CALCULOS: {t}")
        realizar_predicciones_pd = save_backtesting_temp[t]['prediccion']
        n = save_backtesting_temp[t]['n_observables']
        result_df = generate_metrics_pd(realizar_predicciones_pd,n, parametros, str(t))
        save_backtesting_temp[t]['metrics'] = result_df
        logger.info(f"-----------------------------------------------------------------------------------")
    return save_backtesting_temp

#4. Funcion Axuliar: Analisis KS
# Aplicar el formato de mapa de calor
def color_scale(val):
    color = plt.cm.viridis(val / 100)  # Usar colormap viridis
    return f'background-color: rgba({int(color[0]*255)}, {int(color[1]*255)}, {int(color[2]*255)}, {color[3]})'
            
def ks_analysis_pd(
    backtesting: pd.DataFrame
) -> pd.DataFrame:
    """
    Realiza un análisis KS (Kolmogorov-Smirnov) basado en los deciles de probabilidad predicha y aperturas reales.

    Parameters
    ----------
    backtesting : pd.DataFrame
        DataFrame que contiene las predicciones, probabilidades y resultados reales con columnas 
        ['decil_apertura', 'y_pred_proba', 'y_real'].

    Returns
    -------
    pd.DataFrame
        DataFrame con las estadísticas por decil, incluyendo tasa de aperturas, distribución acumulada,
        aperturas predichas y el estadístico KS.
    """
    logger.info("Iniciando análisis KS por deciles de probabilidad...")

    try:
        # Agrupar por decil de apertura para obtener el mínimo, máximo y total de clientes
        #logger.info("Agrupando datos por decil de apertura para calcular estadísticas básicas...")
        grouped = backtesting.groupby('decil_apertura')['y_pred_proba'].agg(['min', 'max', 'count']).reset_index()

        # Renombrar las columnas para mayor claridad
        grouped.columns = ['decil', 'prob_min', 'prob_max', 'total_clientes']

        # Agrupar por decil para calcular las aperturas reales
        #logger.info("Calculando el total de aperturas reales por decil...")
        total_aperturas = backtesting[backtesting['y_real'] == 1].groupby('decil_apertura')['y_real'].count().reset_index()
        total_aperturas.columns = ['decil', 'total_aperturas']

        # Agrupar por decil para calcular las aperturas predichas
        #logger.info("Calculando el total de aperturas predichas por decil...")

        # Fusionar los resultados con el DataFrame original grouped
        #logger.info("Fusionando las estadísticas de aperturas reales con las estadísticas generales por decil...")

        grouped = grouped.merge(total_aperturas, on='decil', how='left')
        # Calcular la tasa de aperturas
        #logger.info("Calculando la tasa de aperturas por decil...")
        grouped['tasa_aperturas'] = grouped['total_aperturas'] / grouped['total_clientes']
        # Ordenar por decil descendente
        #logger.info("Ordenando los datos por decil en orden descendente...")
        grouped = grouped.sort_values(by='decil', ascending=False)

        # Calcular la distribución acumulada de aperturas observadas
        #logger.info("Calculando la distribución acumulada de aperturas observadas...")
        grouped['cum_aperturas'] = grouped['total_aperturas'].cumsum() / grouped['total_aperturas'].sum()

        # Calcular la distribución acumulada de las probabilidades esperadas (clientes por decil)
        #logger.info("Calculando la distribución acumulada de probabilidades esperadas...")
        grouped['cum_prob_esperadas'] = grouped['total_clientes'].cumsum() / grouped['total_clientes'].sum()

        # Calcular el estadístico KS para cada decil
        logger.info("Calculando el estadístico KS para cada decil...")
        grouped['ks_stat'] = np.abs(grouped['cum_aperturas'] - grouped['cum_prob_esperadas'])
        # Restablecer el índice para incluir el decil como columna
        #logger.info("Restableciendo el índice del DataFrame...")
        grouped.reset_index(drop=True, inplace=True)

        #logger.info("Calculando el total de aperturas reales por decil...")
        try:
            total_aperturas_predichas = backtesting[backtesting['y_pred'] == 1].groupby('decil_apertura')['y_pred'].count().reset_index()
            total_aperturas_predichas.columns = ['decil', 'total_aperturas_predichas']
            ## Agrupar por decil para calcular las aperturas predichas
            #logger.info("Calculando el total de aperturas predichas por decil...")
            ## Fusionar los resultados con el DataFrame original grouped
            #logger.info("Fusionando las estadísticas de aperturas reales con las estadísticas generales por decil...")
            grouped = grouped.merge(total_aperturas_predichas, on='decil', how='left')
            grouped['tasa_aperturas_predichas'] = grouped['total_aperturas_predichas'] / grouped['total_clientes']
        except:
            pass
        # Reordenar las columnas para que el decil esté al inicio
        #logger.info("Reordenando las columnas del DataFrame...")
        grouped = grouped[['decil', 'prob_min', 'prob_max', 'total_clientes', 'total_aperturas', 
                           'tasa_aperturas',
                           'cum_aperturas', 'cum_prob_esperadas', 'ks_stat']]
        decil_congruente = (grouped.set_index('decil')['ks_stat'].diff() > 0).replace(False,np.nan).dropna().index
        logger.info(f"Deciles donde el ks aumenta:  {list(decil_congruente)}")

        for col in ['prob_min','prob_max','tasa_aperturas','cum_aperturas','cum_prob_esperadas','ks_stat']:
            grouped[col] = (grouped[col]).apply(lambda x: float("{0:.2f}".format(x*100)))
    
        return grouped
        
    except Exception as e:
        logger.error(f"Error durante el análisis KS: {e}")
        raise

#4. Algoritmo KS: funcion para ejecutar todos los meses
def generate_ks_all(save_backtesting_temp: Any,parametros: Dict[str, Any]):
    """
    Realiza un análisis KS (Kolmogorov-Smirnov) basado en los deciles de probabilidad predicha y aperturas reales.

    Parameters
    ----------
    save_backtesting_temp : Dict
        Pickle en formato dicccionario que complendre en cada llave la 'prediccion' del modelo en un formato DataFrame y ejecuta el aloritmo KS

    Returns
    -------
    Dict
        Pickle  que contiene las predciones junto con el algoritmo ks por cada prediccion o rezago.
    """
    for t in save_backtesting_temp.keys():
        logger.info(f"CALCULOS: {t}")
        realizar_predicciones_pd = save_backtesting_temp[t]['prediccion']
        grouped = ks_analysis_pd(realizar_predicciones_pd)
        save_backtesting_temp[t]['ks'] = grouped
        # try:
        #     ks_analysis_ = grouped.style.applymap(color_scale, subset=['cum_aperturas','ks_stat'])
        # except:
        ks_analysis_ = grouped
        #finally:
        display(ks_analysis_)
        logger.info(f"-----------------------------------------------------------------------------------")
    return save_backtesting_temp