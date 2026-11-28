"""
Konfigurasi dan Data Acuan SPK Rekomendasi Tanaman
FATISDA UNS 2026
Deskripsi tanaman bersumber dari ensiklopedia Wikipedia bahasa Indonesia.
"""

APP_TITLE = "SPK Rekomendasi Tanaman"
APP_SUBTITLE = "Sistem Pendukung Keputusan Berbasis Machine Learning untuk Pemilihan Komoditas Pertanian"

CROP_DETAILS = {
    "Teff": {
        "id_name": "Teff (Eragrostis tef)",
        "desc": "Teff adalah tanaman biji-bijian serealia purba berbutir halus asal Afrika Timur yang kaya zat besi dan bebas gluten (gluten-free), menjadi makanan pokok penting di kawasan Ethiopia.",
        "soil_types": ["black", "brown", "red"],
        "optimal_ph": "5.5 - 7.5",
        "economic_val": "Komoditas pangan pokok dengan nilai pasar tinggi untuk ekspor tepung bebas gluten.",
        "management": "Dapat dibudidayakan pada tanah vertisol maupun lahan berdrainase sedang. Kebutuhan pupuk nitrogen dan fosfor harus seimbang untuk mencegah rebah tanaman."
    },
    "Maize": {
        "id_name": "Jagung (Zea mays)",
        "desc": "Jagung adalah tanaman semusim penghasil biji serealia berkarbohidrat tinggi yang batangnya menghasilkan tongkol. Di Indonesia, jagung merupakan makanan pokok kedua setelah beras serta bahan pakan ternak utama.",
        "soil_types": ["brown", "red", "reddish brown"],
        "optimal_ph": "5.8 - 7.0",
        "economic_val": "Bahan pangan strategis dan komponen utama pakan ternak industri.",
        "management": "Sensitif terhadap kekurangan air saat pembungaan. Membutuhkan tanah gembur tanpa genangan air berkepanjangan."
    },
    "Wheat": {
        "id_name": "Gandum (Triticum aestivum)",
        "desc": "Gandum adalah kelompok tanaman serealia dari genus Triticum yang dibudidayakan untuk diambil bijinya sebagai bahan baku utama pembuatan tepung terigu, roti, dan mi.",
        "soil_types": ["brown", "reddish brown", "black"],
        "optimal_ph": "6.0 - 7.5",
        "economic_val": "Bahan baku tepung terigu untuk industri pangan skala besar.",
        "management": "Memerlukan drainase tanah yang baik untuk mencegah kelembapan berlebih di zona perakaran dan serangan jamur."
    },
    "Barley": {
        "id_name": "Jelai / Barley (Hordeum vulgare)",
        "desc": "Jelai atau barley adalah serealia anggota suku rumput-rumputan (Poaceae) yang tangguh di lahan sejuk dan kering, dimanfaatkan sebagai bahan baku malt industri, pangan berserat, dan pakan ternak.",
        "soil_types": ["brown", "gray", "reddish brown"],
        "optimal_ph": "6.0 - 8.0",
        "economic_val": "Bahan baku industri malt, konsumsi pangan kaya serat, dan pakan konsentrat.",
        "management": "Sesuai untuk lahan marginal dataran tinggi dengan kebutuhan air lebih rendah daripada gandum."
    },
    "Bean": {
        "id_name": "Kacang-kacangan / Buncis (Phaseolus vulgaris)",
        "desc": "Kacang polong buncis adalah tumbuhan legum yang buah polong dan bijinya dimanfaatkan sebagai sayuran berprotein serta mampu mengikat nitrogen bebas untuk menyuburkan tanah.",
        "soil_types": ["brown", "red", "reddish brown"],
        "optimal_ph": "5.8 - 6.8",
        "economic_val": "Sumber protein pangan nabati sekaligus tanaman penyubur tanah pada rotasi tanam.",
        "management": "Efektif dirotasikan setelah komoditas serealia. Penggunaan pupuk nitrogen tidak perlu berlebihan agar nodul akar aktif."
    },
    "Pea": {
        "id_name": "Kacang Kapri / Ercis (Pisum sativum)",
        "desc": "Kapri atau ercis adalah tanaman polong-polongan musim sejuk yang buah polong mudanya dikonsumsi sebagai sayuran segar kaya vitamin dan serat, umum dijumpai di pasar tradisional Indonesia.",
        "soil_types": ["brown", "black", "red"],
        "optimal_ph": "6.0 - 7.5",
        "economic_val": "Komoditas sayuran polong dan legum rotasi penyumbang bahan organik tanah.",
        "management": "Pertumbuhan menurun jika temperatur harian melebihi 30 derajat Celsius. Memerlukan kelembapan tanah yang konsisten."
    },
    "Sorghum": {
        "id_name": "Sorgum (Sorghum bicolor)",
        "desc": "Sorgum adalah tanaman serealia biji-bijian yang sangat toleran terhadap kekeringan dan lahan kritis. Di Indonesia banyak dibudidayakan di Jawa Tengah, Jawa Timur, dan Nusa Tenggara sebagai pangan dan pakan ternak.",
        "soil_types": ["red", "brown", "gray"],
        "optimal_ph": "5.5 - 8.0",
        "economic_val": "Pangan alternatif, bahan pakan ternak, dan bahan baku bioenergi.",
        "management": "Pilihan tepat untuk lahan semi-kering saat ketersediaan air irigasi terbatas."
    },
    "Dagussa": {
        "id_name": "Dagussa / Milet Jemala (Eleusine coracana)",
        "desc": "Dagussa atau milet jemala adalah jenis serealia berbiji kecil dengan bentuk malai menyerupai jari-jemari tangan, memiliki ketahanan tinggi terhadap kemarau dan bijinya dapat disimpan bertahun-tahun.",
        "soil_types": ["red", "brown"],
        "optimal_ph": "5.0 - 7.5",
        "economic_val": "Pangan lokal kaya kalsium dengan risiko pascapanen rendah.",
        "management": "Dapat berproduksi pada tanah bertekstur kasar dengan tingkat kesuburan marginal."
    },
    "Niger seed": {
        "id_name": "Biji Niger / Noug (Guizotia abyssinica)",
        "desc": "Biji niger adalah herba semusim berbunga kuning penghasil biji minyak nabati konsumsi yang tahan pada tanah lempung basah, sekaligus populer di pasar ekspor sebagai pakan biji burung kicau.",
        "soil_types": ["black", "brown"],
        "optimal_ph": "5.5 - 7.0",
        "economic_val": "Bahan baku minyak goreng nabati dan komoditas ekspor pakan burung.",
        "management": "Mampu bertahan pada lahan dengan aerasi terbatas selama puncak periode hujan."
    },
    "Potato": {
        "id_name": "Kentang (Solanum tuberosum)",
        "desc": "Kentang adalah tanaman hortikultura semusim dari suku Solanaceae yang menghasilkan umbi batang di dalam tanah, menjadi komoditas pangan pokok dan sayuran penting di dataran tinggi Indonesia.",
        "soil_types": ["brown", "reddish brown"],
        "optimal_ph": "5.0 - 6.5",
        "economic_val": "Komoditas hortikultura bernilai jual tinggi untuk pasar konsumsi segar dan industri olahan.",
        "management": "Kebutuhan kalium mutlak tinggi untuk pembentukan ukuran umbi. Hindari lahan dengan genangan air."
    },
    "Red Pepper": {
        "id_name": "Cabai Merah (Capsicum annuum)",
        "desc": "Cabai merah adalah tanaman perdu semusim yang buahnya dimanfaatkan secara luas di Indonesia sebagai bumbu masakan pedas, rempah, dan sayuran dengan nilai ekonomis harian yang tinggi.",
        "soil_types": ["red", "brown", "reddish brown"],
        "optimal_ph": "6.0 - 7.0",
        "economic_val": "Komoditas bumbu utama dengan perputaran modal dan margin keuntungan harian tinggi.",
        "management": "Sangat rentan terhadap busuk akar jika tanah becek. Penggunaan bedengan dan saluran drainase terarah diperlukan."
    },
    "Fallow": {
        "id_name": "Bera Lahan / Lahan Istirahat (Fallow)",
        "desc": "Bera adalah teknik agronomi di mana lahan sengaja diistirahatkan dari penanaman selama satu siklus untuk memulihkan kelembapan, bahan organik tanah, dan memutus siklus hama penyakit.",
        "soil_types": ["other", "gray", "brown"],
        "optimal_ph": "Semua",
        "economic_val": "Menjaga daya dukung tanah dan memutus siklus hama penyakit untuk musim berikutnya.",
        "management": "Lahan dapat dibiarkan atau ditanami cover crop ringan untuk mengurangi erosi permukaan."
    }
}

PRESET_SCENARIOS = {
    "Lahan Standar Subur Berimbang": {
        "Ph": 6.2, "K": 310.0, "P": 12.0, "N": 0.20, "Zn": 1.8, "S": 11.5,
        "Soilcolor": "brown",
        "QV2M-W": 8.3, "QV2M-Sp": 9.1, "QV2M-Su": 12.2, "QV2M-Au": 11.0,
        "T2M_MAX-W": 25.5, "T2M_MAX-Sp": 29.8, "T2M_MAX-Su": 24.7, "T2M_MAX-Au": 23.3,
        "T2M_MIN-W": 6.6, "T2M_MIN-Sp": 10.3, "T2M_MIN-Su": 11.6, "T2M_MIN-Au": 8.9,
        "PRECTOTCORR-W": 1.5, "PRECTOTCORR-Sp": 4.0, "PRECTOTCORR-Su": 14.5, "PRECTOTCORR-Au": 4.8,
        "WD10M": 71.5, "GWETTOP": 0.71, "CLOUD_AMT": 51.6, "WS2M_RANGE": 8.2, "PS": 78.4
    },
    "Dataran Tinggi Dingin": {
        "Ph": 6.5, "K": 260.0, "P": 14.0, "N": 0.18, "Zn": 1.5, "S": 10.0,
        "Soilcolor": "reddish brown",
        "QV2M-W": 7.5, "QV2M-Sp": 8.2, "QV2M-Su": 11.0, "QV2M-Au": 9.8,
        "T2M_MAX-W": 21.0, "T2M_MAX-Sp": 26.0, "T2M_MAX-Su": 23.2, "T2M_MAX-Au": 21.0,
        "T2M_MIN-W": 3.5, "T2M_MIN-Sp": 7.0, "T2M_MIN-Su": 9.5, "T2M_MIN-Au": 5.5,
        "PRECTOTCORR-W": 1.0, "PRECTOTCORR-Sp": 3.2, "PRECTOTCORR-Su": 13.0, "PRECTOTCORR-Au": 3.8,
        "WD10M": 65.0, "GWETTOP": 0.68, "CLOUD_AMT": 48.0, "WS2M_RANGE": 7.5, "PS": 75.5
    },
    "Lahan Kering dan Semi-Arid": {
        "Ph": 7.4, "K": 420.0, "P": 8.0, "N": 0.12, "Zn": 1.2, "S": 8.0,
        "Soilcolor": "red",
        "QV2M-W": 7.8, "QV2M-Sp": 8.5, "QV2M-Su": 11.5, "QV2M-Au": 10.2,
        "T2M_MAX-W": 28.5, "T2M_MAX-Sp": 32.5, "T2M_MAX-Su": 26.8, "T2M_MAX-Au": 25.0,
        "T2M_MIN-W": 8.0, "T2M_MIN-Sp": 12.5, "T2M_MIN-Su": 13.0, "T2M_MIN-Au": 10.5,
        "PRECTOTCORR-W": 0.5, "PRECTOTCORR-Sp": 2.5, "PRECTOTCORR-Su": 9.0, "PRECTOTCORR-Au": 2.5,
        "WD10M": 85.0, "GWETTOP": 0.58, "CLOUD_AMT": 42.0, "WS2M_RANGE": 9.5, "PS": 81.2
    },
    "Lahan Basah Vertisol (Lempung Hitam)": {
        "Ph": 6.8, "K": 380.0, "P": 11.0, "N": 0.22, "Zn": 2.1, "S": 15.0,
        "Soilcolor": "black",
        "QV2M-W": 8.8, "QV2M-Sp": 9.8, "QV2M-Su": 13.2, "QV2M-Au": 11.8,
        "T2M_MAX-W": 24.5, "T2M_MAX-Sp": 28.5, "T2M_MAX-Su": 24.0, "T2M_MAX-Au": 22.8,
        "T2M_MIN-W": 7.2, "T2M_MIN-Sp": 11.0, "T2M_MIN-Su": 12.5, "T2M_MIN-Au": 9.8,
        "PRECTOTCORR-W": 2.2, "PRECTOTCORR-Sp": 4.8, "PRECTOTCORR-Su": 17.5, "PRECTOTCORR-Au": 5.8,
        "WD10M": 70.0, "GWETTOP": 0.77, "CLOUD_AMT": 55.0, "WS2M_RANGE": 8.0, "PS": 77.8
    }
}
