import io
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from flask import Flask, render_template, jsonify, request
from PIL import Image
from torchvision import transforms

app = Flask(__name__)

# மாடலில் உள்ள அதே கிளாஸ் பெயர்களை இங்கே கொடுக்கவும்
CLASSES = [
    "Alluvial_Soil",
    "Arid_Soil",
    "Black_Soil",
    "Laterite_Soil",
    "Mountain_Soil",
    "Red_Soil",
    "Yellow_Soil",
]

CROP_DETAILS = {
    "Rice": {"water": "High", "duration": "120 - 150 days"},
    "Wheat": {"water": "Moderate", "duration": "110 - 130 days"},
    "Sugarcane": {"water": "High", "duration": "10 - 12 months"},
    "Maize": {"water": "Moderate", "duration": "90 - 110 days"},
    "Pulses": {"water": "Low", "duration": "60 - 90 days"},
    "Vegetables": {"water": "Moderate", "duration": "45 - 75 days"},
    "Pearl Millet (Bajra)": {"water": "Low", "duration": "75 - 90 days"},
    "Barley": {"water": "Low", "duration": "90 - 110 days"},
    "Sorghum": {"water": "Low", "duration": "100 - 120 days"},
    "Sorghum (Jowar)": {"water": "Low", "duration": "100 - 120 days"},
    "Cluster Bean (Guar)": {"water": "Low", "duration": "80 - 100 days"},
    "Dates": {"water": "Low - Moderate", "duration": "Perennial crop"},
    "Cotton": {"water": "Moderate", "duration": "150 - 180 days"},
    "Chickpea": {"water": "Low", "duration": "90 - 110 days"},
    "Soybean": {"water": "Moderate", "duration": "90 - 105 days"},
    "Cashew": {"water": "Low - Moderate", "duration": "Perennial crop"},
    "Tea": {"water": "High (Good drainage)", "duration": "Perennial crop"},
    "Coffee": {"water": "Moderate - High", "duration": "Perennial crop"},
    "Rubber": {"water": "High", "duration": "Perennial crop"},
    "Coconut": {"water": "Moderate - High", "duration": "Perennial crop"},
    "Apple": {"water": "Moderate", "duration": "Perennial crop"},
    "Potato": {"water": "Moderate", "duration": "80 - 110 days"},
    "Groundnut": {"water": "Low - Moderate", "duration": "100 - 120 days"},
    "Millet": {"water": "Low", "duration": "70 - 95 days"},
    "Castor": {"water": "Low", "duration": "120 - 150 days"},
    "Oilseeds": {"water": "Low - Moderate", "duration": "85 - 110 days"},
}

CROP_RECOMMENDATIONS = {
    "Alluvial_Soil": {
        "season": "Kharif & Rabi",
        "care_tips": "Rich fertile soil; add nitrogen and organic compost to boost yield and ensure proper drainage.",
        "ph": "6.8",
        "moisture": "34%",
        "composition": {"clay": 28, "silt": 44, "sand": 28},
        "npk": {
            "nitrogen": [0.55, 0.62, 0.68, 0.72, 0.70, 0.75],
            "phosphorus": [0.35, 0.40, 0.44, 0.48, 0.46, 0.50],
            "potassium": [0.45, 0.50, 0.52, 0.58, 0.60, 0.62],
        },
        "by_season": {
            "Kharif": ["Rice", "Maize", "Pulses"],
            "Rabi": ["Wheat", "Sugarcane", "Pulses"],
            "Summer": ["Maize", "Vegetables"],
            "Spring & Summer": ["Maize", "Vegetables"],
            "Monsoon / Kharif": ["Rice", "Maize", "Pulses"],
        },
        "all_crops": ["Rice", "Wheat", "Sugarcane", "Maize", "Pulses"],
    },
    "Arid_Soil": {
        "season": "Kharif / Dry Season",
        "care_tips": "Low moisture retention; use drip irrigation and add organic manure regularly.",
        "ph": "7.8",
        "moisture": "12%",
        "composition": {"clay": 10, "silt": 15, "sand": 75},
        "npk": {
            "nitrogen": [0.18, 0.20, 0.22, 0.19, 0.21, 0.24],
            "phosphorus": [0.22, 0.25, 0.24, 0.26, 0.28, 0.27],
            "potassium": [0.38, 0.42, 0.40, 0.44, 0.45, 0.46],
        },
        "by_season": {
            "Kharif": ["Pearl Millet (Bajra)", "Sorghum", "Cluster Bean (Guar)"],
            "Rabi": ["Barley"],
            "Summer": ["Pearl Millet (Bajra)", "Dates"],
            "Spring & Summer": ["Dates"],
            "Monsoon / Kharif": ["Pearl Millet (Bajra)", "Sorghum", "Cluster Bean (Guar)"],
        },
        "all_crops": ["Pearl Millet (Bajra)", "Barley", "Sorghum", "Cluster Bean (Guar)", "Dates"],
    },
    "Black_Soil": {
        "season": "Kharif & Rabi",
        "care_tips": "High moisture retention; prevent waterlogging and perform deep ploughing during summer.",
        "ph": "7.4",
        "moisture": "38%",
        "composition": {"clay": 56, "silt": 26, "sand": 18},
        "npk": {
            "nitrogen": [0.36, 0.40, 0.45, 0.42, 0.48, 0.50],
            "phosphorus": [0.30, 0.34, 0.38, 0.36, 0.40, 0.42],
            "potassium": [0.55, 0.60, 0.64, 0.62, 0.68, 0.70],
        },
        "by_season": {
            "Kharif": ["Cotton", "Sorghum (Jowar)", "Soybean"],
            "Rabi": ["Wheat", "Chickpea"],
            "Summer": ["Sorghum (Jowar)"],
            "Spring & Summer": ["Sorghum (Jowar)"],
            "Monsoon / Kharif": ["Cotton", "Sorghum (Jowar)", "Soybean"],
        },
        "all_crops": ["Cotton", "Sorghum (Jowar)", "Wheat", "Chickpea", "Soybean"],
    },
    "Laterite_Soil": {
        "season": "Monsoon / Kharif",
        "care_tips": "Acidic in nature; apply agricultural lime and organic compost to improve fertility.",
        "ph": "5.5",
        "moisture": "26%",
        "composition": {"clay": 42, "silt": 23, "sand": 35},
        "npk": {
            "nitrogen": [0.28, 0.32, 0.36, 0.34, 0.38, 0.40],
            "phosphorus": [0.18, 0.22, 0.25, 0.24, 0.27, 0.29],
            "potassium": [0.24, 0.28, 0.30, 0.32, 0.35, 0.36],
        },
        "by_season": {
            "Kharif": ["Cashew", "Tea", "Coffee", "Rubber", "Coconut"],
            "Rabi": ["Coconut", "Tea"],
            "Summer": ["Coconut", "Cashew"],
            "Spring & Summer": ["Tea", "Cashew"],
            "Monsoon / Kharif": ["Cashew", "Tea", "Coffee", "Rubber", "Coconut"],
        },
        "all_crops": ["Cashew", "Tea", "Coffee", "Rubber", "Coconut"],
    },
    "Mountain_Soil": {
        "season": "Spring & Summer",
        "care_tips": "Terrace farming and good drainage are essential to prevent soil erosion.",
        "ph": "6.1",
        "moisture": "29%",
        "composition": {"clay": 26, "silt": 36, "sand": 38},
        "npk": {
            "nitrogen": [0.48, 0.54, 0.58, 0.62, 0.60, 0.65],
            "phosphorus": [0.28, 0.32, 0.36, 0.35, 0.38, 0.40],
            "potassium": [0.34, 0.38, 0.42, 0.45, 0.44, 0.48],
        },
        "by_season": {
            "Kharif": ["Maize", "Tea"],
            "Rabi": ["Barley", "Potato"],
            "Summer": ["Apple", "Potato", "Maize", "Tea"],
            "Spring & Summer": ["Apple", "Potato", "Barley", "Maize", "Tea"],
            "Monsoon / Kharif": ["Maize", "Tea"],
        },
        "all_crops": ["Apple", "Potato", "Barley", "Maize", "Tea"],
    },
    "Red_Soil": {
        "season": "Kharif",
        "care_tips": "Well-drained porous soil; schedule regular irrigation and enrich with green manure.",
        "ph": "6.4",
        "moisture": "22%",
        "composition": {"clay": 24, "silt": 22, "sand": 54},
        "npk": {
            "nitrogen": [0.25, 0.30, 0.34, 0.32, 0.36, 0.39],
            "phosphorus": [0.22, 0.26, 0.28, 0.30, 0.32, 0.34],
            "potassium": [0.35, 0.40, 0.43, 0.45, 0.47, 0.50],
        },
        "by_season": {
            "Kharif": ["Groundnut", "Millet", "Pulses", "Potato", "Castor"],
            "Rabi": ["Pulses", "Potato"],
            "Summer": ["Groundnut", "Castor"],
            "Spring & Summer": ["Groundnut", "Castor"],
            "Monsoon / Kharif": ["Groundnut", "Millet", "Pulses", "Potato", "Castor"],
        },
        "all_crops": ["Groundnut", "Millet", "Pulses", "Potato", "Castor"],
    },
    "Yellow_Soil": {
        "season": "Kharif",
        "care_tips": "Supplement with phosphorus and organic matter; maintain moderate irrigation.",
        "ph": "6.2",
        "moisture": "25%",
        "composition": {"clay": 30, "silt": 32, "sand": 38},
        "npk": {
            "nitrogen": [0.30, 0.35, 0.38, 0.40, 0.42, 0.45],
            "phosphorus": [0.20, 0.24, 0.28, 0.27, 0.30, 0.33],
            "potassium": [0.32, 0.36, 0.40, 0.42, 0.44, 0.46],
        },
        "by_season": {
            "Kharif": ["Rice", "Maize", "Groundnut", "Oilseeds", "Pulses"],
            "Rabi": ["Pulses", "Oilseeds"],
            "Summer": ["Groundnut", "Maize"],
            "Spring & Summer": ["Maize", "Groundnut"],
            "Monsoon / Kharif": ["Rice", "Maize", "Groundnut", "Oilseeds", "Pulses"],
        },
        "all_crops": ["Rice", "Maize", "Groundnut", "Oilseeds", "Pulses"],
    },
}

DEFAULT_RECOMMENDATION = {
    "season": "Not specified",
    "care_tips": "Conduct a local soil test and apply balanced organic nutrients.",
    "ph": "6.5",
    "moisture": "25%",
    "composition": {"clay": 34, "silt": 33, "sand": 33},
    "npk": {
        "nitrogen": [0.30, 0.35, 0.40, 0.42, 0.45, 0.48],
        "phosphorus": [0.25, 0.28, 0.30, 0.32, 0.35, 0.36],
        "potassium": [0.35, 0.38, 0.42, 0.44, 0.46, 0.50],
    },
    "by_season": {},
    "all_crops": ["No crop data mapped for this soil class"],
}

LAB_SPECIES_PROFILES = [
    {
        "id": "coconut",
        "type": "trees",
        "en": "Coconut Sapling",
        "ta": "தென்னை கன்று",
        "ph": [5.5, 7.5],
        "n": [200, 450],
        "p": [20, 65],
        "k": [180, 450],
        "growth_en": "Strong root & frond growth with balanced K and moisture.",
        "growth_ta": "சீரான பொட்டாசியம் மற்றும் ஈரப்பதத்துடன் வலுவான வேர் & ஓலை வளர்ச்சி கிடைக்கும்.",
    },
    {
        "id": "mango",
        "type": "trees",
        "en": "Mango Sapling",
        "ta": "மா கன்று",
        "ph": [5.5, 7.5],
        "n": [180, 400],
        "p": [18, 55],
        "k": [150, 380],
        "growth_en": "Good canopy establishment; avoid waterlogging around sapling.",
        "growth_ta": "நல்ல கிளை மற்றும் இலை வளர்ச்சி கிடைக்கும்; கன்றைச் சுற்றி தண்ணீர் தேங்கக் கூடாது.",
    },
    {
        "id": "moringa",
        "type": "trees",
        "en": "Drumstick / Moringa",
        "ta": "முருங்கை கன்று",
        "ph": [6.0, 7.8],
        "n": [150, 380],
        "p": [15, 50],
        "k": [120, 340],
        "growth_en": "Fast establishment in well-drained soil with moderate fertility.",
        "growth_ta": "நல்ல வடிகால் உள்ள மண்ணில் வேகமாக வளர்ந்து நல்ல மகசூல் தரும்.",
    },
    {
        "id": "banana",
        "type": "crops",
        "en": "Banana",
        "ta": "வாழை",
        "ph": [6.0, 7.5],
        "n": [240, 500],
        "p": [25, 70],
        "k": [220, 500],
        "growth_en": "Needs high K and organic matter for healthy bunch development.",
        "growth_ta": "நல்ல தார் பிடிக்க அதிக பொட்டாசியம் மற்றும் மக்கிய உரம் அவசியம்.",
    },
    {
        "id": "paddy",
        "type": "crops",
        "en": "Rice / Paddy",
        "ta": "நெல்",
        "ph": [5.5, 7.0],
        "n": [220, 460],
        "p": [20, 60],
        "k": [140, 350],
        "growth_en": "Thrives in moist soils with adequate Nitrogen and Phosphorus.",
        "growth_ta": "போதுமான நைட்ரஜன் மற்றும் பாஸ்பரஸ் உள்ள ஈரமான மண்ணில் செழித்து வளரும்.",
    },
    {
        "id": "maize",
        "type": "crops",
        "en": "Maize",
        "ta": "மக்காச்சோளம்",
        "ph": [5.8, 7.5],
        "n": [200, 420],
        "p": [20, 60],
        "k": [140, 340],
        "growth_en": "Responds well to balanced N and well-aerated root zone.",
        "growth_ta": "சீரான நைட்ரஜன் மற்றும் காற்றோட்டமான மண்ணில் நன்றாக வளரும்.",
    },
]


def _range_score(val, low, high):
    if low <= val <= high:
        return 100
    dist = ((low - val) / max(low, 1.0)) if val < low else ((val - high) / max(high, 1.0))
    return max(20, round(100 - dist * 110))


def _compute_species_score(ph, n, p, k, oc, ec, sp):
    s_ph = _range_score(ph, sp["ph"][0], sp["ph"][1])
    s_n = _range_score(n, sp["n"][0], sp["n"][1])
    s_p = _range_score(p, sp["p"][0], sp["p"][1])
    s_k = _range_score(k, sp["k"][0], sp["k"][1])
    oc_bonus = 100 if oc >= 0.5 else 70
    ec_penalty = 65 if ec > 1.5 else 100

    weighted = round(
        s_ph * 0.25 + s_n * 0.22 + s_p * 0.18 + s_k * 0.22 + oc_bonus * 0.08 + ec_penalty * 0.05
    )
    return min(98, max(25, weighted))


class SoilNet(nn.Module):
    def __init__(self, num_classes=7):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 16, kernel_size=3, padding=1)
        self.fc1 = nn.Linear(16 * 112 * 112, num_classes)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = F.max_pool2d(x, 2)
        x = x.view(x.size(0), -1)
        return self.fc1(x)


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = SoilNet(num_classes=7).to(device)

model_path = os.path.join(os.path.dirname(__file__), "soil_model.pth")
if os.path.exists(model_path):
    model.load_state_dict(torch.load(model_path, map_location=device))
model.eval()

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])


@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")


@app.route("/lab", methods=["GET"])
def lab_page():
    return render_template("lab_preview.html")


@app.route("/lab-predict", methods=["POST"])
def lab_predict():
    data = request.get_json(silent=True) or request.form or {}
    try:
        ph = float(data.get("ph", 6.8))
        n = float(data.get("n", 240))
        p = float(data.get("p", 28))
        k = float(data.get("k", 185))
        oc = float(data.get("oc", 0.62))
        ec = float(data.get("ec", 0.35))
    except (TypeError, ValueError):
        return jsonify({"error": "Invalid numeric lab values"}), 400

    target = str(data.get("target", "all")).lower()
    if target not in ("all", "trees", "crops"):
        target = "all"

    if ph < 5.5:
        ph_status_ta, ph_status_en = "அமிலத்தன்மை", "Acidic"
    elif ph > 7.8:
        ph_status_ta, ph_status_en = "காரத்தன்மை", "Alkaline"
    else:
        ph_status_ta, ph_status_en = "சீரான pH", "Balanced"

    filtered_species = [
        sp for sp in LAB_SPECIES_PROFILES if target == "all" or sp["type"] == target
    ]
    suitability_list = []
    for sp in filtered_species:
        score = _compute_species_score(ph, n, p, k, oc, ec, sp)
        suitability_list.append({
            "id": sp["id"],
            "type": sp["type"],
            "name_ta": sp["ta"],
            "name_en": sp["en"],
            "score": score,
            "growth_ta": sp["growth_ta"],
            "growth_en": sp["growth_en"],
        })
    suitability_list.sort(key=lambda x: x["score"], reverse=True)

    nutrients = [
        {
            "param_ta": "மண் pH",
            "param_en": "Soil pH",
            "value": f"{ph}",
            "ideal": "5.8 - 7.5",
            "status_ta": "குறைவு / அமிலம்" if ph < 5.8 else ("அதிகம் / காரம்" if ph > 7.5 else "சரியானது"),
            "status_en": "Acidic (Low)" if ph < 5.8 else ("Alkaline (High)" if ph > 7.5 else "Optimal"),
        },
        {
            "param_ta": "நைட்ரஜன் (N)",
            "param_en": "Nitrogen (N)",
            "value": f"{n} kg/ha",
            "ideal": "200 - 420 kg/ha",
            "status_ta": "குறைவு" if n < 200 else "போதுமானது",
            "status_en": "Deficient" if n < 200 else "Sufficient",
        },
        {
            "param_ta": "பாஸ்பரஸ் (P)",
            "param_en": "Phosphorus (P)",
            "value": f"{p} kg/ha",
            "ideal": "20 - 60 kg/ha",
            "status_ta": "குறைவு" if p < 20 else "போதுமானது",
            "status_en": "Deficient" if p < 20 else "Sufficient",
        },
        {
            "param_ta": "பொட்டாசியம் (K)",
            "param_en": "Potassium (K)",
            "value": f"{k} kg/ha",
            "ideal": "150 - 400 kg/ha",
            "status_ta": "குறைவு" if k < 150 else "போதுமானது",
            "status_en": "Deficient" if k < 150 else "Sufficient",
        },
    ]

    amendments = []
    if ph < 5.8:
        amendments.append({
            "ta": "மண் அமிலத்தன்மையாக உள்ளது: கன்று நடும் முன் வேளாண் ஆலோசனைப்படி சுண்ணாம்பு மற்றும் மக்கிய தொழுஉரம் சேர்க்கவும்.",
            "en": "Soil is acidic: incorporate agricultural lime and well-decomposed farmyard manure before planting saplings.",
        })
    elif ph > 7.5:
        amendments.append({
            "ta": "மண் காரத்தன்மையாக உள்ளது: ஜிப்சம் மற்றும் இயற்கை கரிம உரங்கள் சேர்த்து மண்ணின் தன்மையைச் சீராக்கவும்.",
            "en": "Soil is alkaline: apply gypsum and organic compost to help balance root-zone pH.",
        })
    if n < 200:
        amendments.append({
            "ta": "நைட்ரஜன் குறைவாக உள்ளது: பசுந்தாள் உரம், மக்கிய உரம் அல்லது பரிந்துரைக்கப்பட்ட N உரத்தை அளவாக இடவும்.",
            "en": "Nitrogen is low: add green manure, compost, or recommended split nitrogen doses.",
        })
    if p < 20:
        amendments.append({
            "ta": "பாஸ்பரஸ் குறைவாக உள்ளது: அடித்தள உரமாக பாஸ்பரஸ் சத்து மற்றும் மக்கிய உரம் சேர்ப்பது வேர் வளர்ச்சிக்கு உதவும்.",
            "en": "Phosphorus is low: supply basal phosphorus and organic matter to support early root development.",
        })
    if k < 150:
        amendments.append({
            "ta": "பொட்டாசியம் குறைவாக உள்ளது: மரங்கள் மற்றும் பயிர்களின் வளர்ச்சிக்கும் தரத்திற்கும் பரிந்துரைக்கப்பட்ட K உரம் அல்லது மக்கிய உரம் சேர்க்கவும்.",
            "en": "Potassium is low: supplement potassium to improve plant vigor, flowering, and fruit/grain quality.",
        })
    if ec > 1.5:
        amendments.append({
            "ta": "உப்புத்தன்மை (EC) சற்று அதிகமாக உள்ளது: நல்ல வடிகால் வசதி மற்றும் தரமான நீர்ப் பாசனம் அவசியம்.",
            "en": "Salinity (EC) is elevated: ensure proper drainage and use good-quality irrigation water.",
        })
    if not amendments:
        amendments.append({
            "ta": "உங்கள் Lab சத்து மதிப்புகள் சீராக உள்ளன; கன்று நட்ட பிறகு வழக்கமான ஈரப்பதம் மற்றும் இயற்கை மூடாக்கு பராமரித்தால் போதும்.",
            "en": "Your lab nutrient levels are well-balanced; maintain steady moisture and organic mulching after planting.",
        })

    return jsonify({
        "lab": {"ph": ph, "n": n, "p": p, "k": k, "oc": oc, "ec": ec, "target": target},
        "ph_status_ta": ph_status_ta,
        "ph_status_en": ph_status_en,
        "suitability": suitability_list,
        "nutrients": nutrients,
        "amendments": amendments,
    })


@app.route("/predict", methods=["POST"])
def predict():
    if "image" not in request.files:
        return jsonify({"error": "No image provided"}), 400

    file = request.files["image"]
    if file.filename == "":
        return jsonify({"error": "Empty filename"}), 400

    selected_season = request.form.get("season", "All")

    img = Image.open(io.BytesIO(file.read())).convert("RGB")
    img_tensor = transform(img).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(img_tensor)
        probabilities = F.softmax(outputs, dim=1)
        confidence, predicted_idx = torch.max(probabilities, 1)

    detected_soil = CLASSES[predicted_idx.item()]
    rec = CROP_RECOMMENDATIONS.get(detected_soil, DEFAULT_RECOMMENDATION)

    if selected_season and selected_season != "All":
        matched_crops = rec["by_season"].get(selected_season)
        if matched_crops:
            crops_to_show = matched_crops
            season_note = f"Crops suitable for the {selected_season} season are shown."
        else:
            crops_to_show = rec["all_crops"]
            season_note = f"No separate list for {selected_season}; general crops for this soil are shown."
    else:
        crops_to_show = rec["all_crops"]
        season_note = "Crops suitable for all seasons are shown."

    crop_info_list = []
    for crop_name in crops_to_show:
        info = CROP_DETAILS.get(crop_name, {"water": "Moderate", "duration": "Seasonal"})
        crop_info_list.append({
            "name": crop_name,
            "water": info["water"],
            "duration": info["duration"],
        })

    return jsonify({
        "soil_type": detected_soil,
        "confidence": float(f"{confidence.item() * 100:.2f}"),
        "selected_season": selected_season,
        "season": rec["season"],
        "care_tips": rec["care_tips"],
        "ph": rec["ph"],
        "moisture": rec["moisture"],
        "composition": rec["composition"],
        "npk": rec["npk"],
        "crops": crops_to_show,
        "crop_details": crop_info_list,
        "season_note": season_note,
    })


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)