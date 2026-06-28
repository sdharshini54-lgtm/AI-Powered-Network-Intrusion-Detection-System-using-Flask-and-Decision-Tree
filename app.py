from flask import Flask, render_template, request, jsonify
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
import warnings
warnings.filterwarnings('ignore')

app = Flask(__name__)

# Train model when app starts
print("Training model...")
train_df = pd.read_csv("train.csv")
test_df  = pd.read_csv("test.csv")

train_df.dropna(inplace=True)
test_df.dropna(inplace=True)

text_columns = ['protocol_type', 'service', 'flag']
le = LabelEncoder()
encoders = {}
for col in text_columns:
    combined = pd.concat([train_df[col], test_df[col]])
    le.fit(combined)
    encoders[col] = dict(zip(le.classes_, le.transform(le.classes_)))
    train_df[col] = le.transform(train_df[col])
    test_df[col]  = le.transform(test_df[col])

train_df['class'] = train_df['class'].map({'normal': 0, 'anomaly': 1})

features = ['duration','protocol_type','service','flag',
            'src_bytes','dst_bytes','logged_in','count',
            'srv_count','serror_rate','rerror_rate',
            'same_srv_rate','diff_srv_rate','dst_host_count',
            'dst_host_srv_count','dst_host_same_srv_rate',
            'dst_host_serror_rate']

X_train = train_df[features]
y_train = train_df['class']

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)

model = DecisionTreeClassifier(random_state=42)
model.fit(X_train, y_train)
print("Model ready!")

@app.route('/')
def home():
    return render_template('index.html', encoders=encoders)

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.json
        protocol = encoders['protocol_type'].get(data['protocol_type'], 0)
        service  = encoders['service'].get(data['service'], 0)
        flag     = encoders['flag'].get(data['flag'], 0)

        input_data = [[
            float(data['duration']),
            protocol,
            service,
            flag,
            float(data['src_bytes']),
            float(data['dst_bytes']),
            float(data['logged_in']),
            float(data['count']),
            float(data['srv_count']),
            float(data['serror_rate']),
            float(data['rerror_rate']),
            float(data['same_srv_rate']),
            float(data['diff_srv_rate']),
            float(data['dst_host_count']),
            float(data['dst_host_srv_count']),
            float(data['dst_host_same_srv_rate']),
            float(data['dst_host_serror_rate'])
        ]]

        input_scaled = scaler.transform(input_data)
        prediction   = model.predict(input_scaled)[0]

        if prediction == 1:
            result = {"status": "ATTACK", "message": "⚠️ Network Attack Detected!", "color": "red", "risk": "HIGH RISK"}
        else:
            result = {"status": "NORMAL", "message": "✅ Normal Traffic", "color": "green", "risk": "SAFE"}

        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)})

if __name__ == '__main__':
    app.run(debug=True, port=5500)