import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

def rename_cols(data):
    data = data.rename(columns={
        "Wilderness_Area1": "Rawah_Wild_A",
        "Wilderness_Area2": "Neota_Wild_A",
        "Wilderness_Area3": "Comanche_Wild_A",
        "Wilderness_Area4": "CachelaPoudre_Wild_A",

        "Soil_Type1":  "Cathedral_family_ST",
        "Soil_Type2":  "Vanet_Ratake_families_ST",
        "Soil_Type3":  "Haploborolis_ST",
        "Soil_Type4":  "Ratake_family_ST",
        "Soil_Type5":  "Vanet_family_ST",
        "Soil_Type6":  "Vanet_Wetmore_families_ST",
        "Soil_Type7":  "Gothic_family_ST",
        "Soil_Type8":  "Supervisor_Limber_families_ST",
        "Soil_Type9":  "Troutville_family_ST",
        "Soil_Type10": "Bullwark_Catamount_families_ST1",
        "Soil_Type11": "Bullwark_Catamount_families_ST2",
        "Soil_Type12": "Legault_family_ST",
        "Soil_Type13": "Catamount_Bullwark_family_ST",
        "Soil_Type14": "Pachic_Argiborolis_Aquolis_ST",
        "Soil_Type15": "Unspecified_ST",
        "Soil_Type16": "Cryaquolis_Cryoborolis_ST",
        "Soil_Type17": "Gateview_family_ST",
        "Soil_Type18": "Rogert_family_ST",
        "Soil_Type19": "Typic_Cryaquolis_Borohemists_ST",
        "Soil_Type20": "Typic_Cryaquepts_Cryaquolls_ST",
        "Soil_Type21": "Typic_Cryaquolls_Leighcan_family_ST",
        "Soil_Type22": "Leighcan_till_substratum_bouldery_ST",
        "Soil_Type23": "Leighcan_till_substratum_Cryaquolls_ST",
        "Soil_Type24": "Leighcan_extremely_stony_ST",
        "Soil_Type25": "Leighcan_warm_extremely_stony_ST",
        "Soil_Type26": "Granile_Catamount_families_ST",
        "Soil_Type27": "Leighcan_warm_Rock_outcrop_ST",
        "Soil_Type28": "Leighcan_Rock_outcrop_ST",
        "Soil_Type29": "Como_Legault_families_ST",
        "Soil_Type30": "Como_Rock_Land_Legault_ST",
        "Soil_Type31": "Leighcan_Catamount_families_ST",
        "Soil_Type32": "Catamount_Rock_outcrop_Leighcan_ST",
        "Soil_Type33": "Leighcan_Catamount_Rock_outcrop_ST",
        "Soil_Type34": "Cryorthents_Rock_land_ST",
        "Soil_Type35": "Cryumbrepts_Rock_outcrop_Cryaquepts_ST",
        "Soil_Type36": "Bross_Rock_land_Cryumbrepts_ST",
        "Soil_Type37": "Rock_outcrop_Cryumbrepts_Cryorthents_ST",
        "Soil_Type38": "Leighcan_Moran_Cryaquolls_ST",
        "Soil_Type39": "Moran_Cryorthents_Leighcan_ST",
        "Soil_Type40": "Moran_Cryorthents_Rock_land_ST"
    })
    return data

def aspect_to_direction(degree):
    degree = degree % 360  # normalize
    if degree < 22.5 or degree >= 337.5:
        return "N"
    elif degree < 67.5:
        return "NE"
    elif degree < 112.5:
        return "E"
    elif degree < 157.5:
        return "SE"
    elif degree < 202.5:
        return "S"
    elif degree < 247.5:
        return "SW"
    elif degree < 292.5:
        return "W"
    else:
        return "NW"
    
def detect_outliers(data,cols):
    for col in cols:
        Q1 = data[col].quantile(0.25)
        Q3 = data[col].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 2*IQR
        upper_bound = Q3 + 2*IQR
        outliers = data[(data[col]<lower_bound) | (data[col] > upper_bound)]
        return outliers,lower_bound,upper_bound
     
def detecting_low_importance_features(data) : 
    for col in data.columns :
        if data[col].std() == 0 :
            print(col)
            data.drop(columns = col , inplace = True)
    return data        

def feature_engineering(data):
    data['Elevation_logged'] = np.log1p(data['Elevation'])
    data['Elevation_km'] = data['Elevation']//1000
    data['Elevation_root'] = np.sqrt(data['Elevation'])

    data["Elev_x_Road"] = data["Elevation"] * data["Horizontal_Distance_To_Roadways"]
    data["Elev_div_Road"] = data["Elevation"] / (data["Horizontal_Distance_To_Roadways"] + 1)
    data["Elevation_Bin"] = pd.cut(data["Elevation"],
                                   bins=[0, 2500, 3000, 4000],
                                   labels=[0, 1, 2])
    data["Elev_x_Hydro"] = data["Elevation"] * data["Horizontal_Distance_To_Hydrology"]
    data["Elev_div_Hydro"] = data["Elevation"] / (data["Horizontal_Distance_To_Hydrology"] + 1)

    data["Aspect_dir"] = data["Aspect"].apply(aspect_to_direction)
    bins = [0, 22.5, 67.5, 112.5, 157.5, 202.5, 247.5, 292.5, 337.5, 360]
    labels = ["N","NE","E","SE","S","SW","W","NW","N"]
    data["Aspect_dir"] = pd.cut(data["Aspect"] % 360, bins=bins, labels=labels, right=False, include_lowest=True,ordered=False)
    
    data['tan_slope'] = np.tan(np.deg2rad(data['Slope']))
    data['sin_slope'] = np.sin(np.deg2rad(data['Slope']))

    data['Distance_To_Hydrology'] = np.sqrt( np.pow(data['Horizontal_Distance_To_Hydrology'],2) + np.pow(data['Vertical_Distance_To_Hydrology'],2) )
    #data ,_,_  = detect_outliers(data,data.select_dtypes('number').columns)
    return data

def preprocessing(data):
    data.dropna(inplace=True)
    data.drop_duplicates(inplace=True)
    data = rename_cols(data)
    data = detecting_low_importance_features(data)
    data = feature_engineering(data)

    X = data.select_dtypes('number').drop(columns=['Cover_Type'])
    y = data['Cover_Type']
    X_train,X_test,y_train,y_test = train_test_split(X,y,train_size=.8,random_state=42)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    return X_train_scaled,X_test_scaled,y_train,y_test,scaler







