from django.shortcuts import render

from .forms import NasabahPredictionForm
from .ml_service import get_dashboard_and_metrics, predict_customer


def index(request):
    summary = get_dashboard_and_metrics()
    prediction = None

    if request.method == "POST":
        form = NasabahPredictionForm(request.POST)
        if form.is_valid():
            prediction = predict_customer(form.cleaned_data)
    else:
        form = NasabahPredictionForm()

    context = {
        "form": form,
        "prediction": prediction,
        "summary": summary,
    }
    return render(request, "predictor/index.html", context)