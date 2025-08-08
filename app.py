from flask import Flask, render_template, request
from model.predictor import predict_next_word  # make sure this is correct path

app = Flask(__name__)


@app.route('/', methods=['GET', 'POST'])
def index():
    prediction = None
    if request.method == 'POST':
        input_text = request.form['input_text']
        print(f"User input: {input_text}")
        prediction = predict_next_word(input_text)
        print(f"Prediction result: {prediction}")
    return render_template('index.html', prediction=prediction)


if __name__ == '__main__':
    app.run(debug=True, port=8080)
