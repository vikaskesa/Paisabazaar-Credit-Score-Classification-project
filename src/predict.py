from src import featureEngineering as fe
from src.model_loader import load_models

model,preprocessor,label_encoder=load_models()

def predict_credit_score(input_df):

    input_df = fe.create_features(input_df)
    processed_data= preprocessor.transform(input_df)
    prediction = model.predict(processed_data)
    prediction_label = label_encoder.inverse_transform(prediction)

    return prediction_label[0]