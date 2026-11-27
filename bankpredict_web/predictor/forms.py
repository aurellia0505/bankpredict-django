from django import forms

JOB_CHOICES = [
    ("admin.", "Administrasi"),
    ("blue-collar", "Pekerja Lapangan / Kasar"),
    ("entrepreneur", "Wirausaha"),
    ("housemaid", "Asisten Rumah Tangga"),
    ("management", "Manajemen"),
    ("retired", "Pensiunan"),
    ("self-employed", "Wiraswasta / Pekerja Mandiri"),
    ("services", "Jasa / Layanan"),
    ("student", "Mahasiswa / Pelajar"),
    ("technician", "Teknisi"),
    ("unemployed", "Belum / Tidak Bekerja"),
    ("unknown", "Tidak Diketahui"),
]

MARITAL_CHOICES = [
    ("single", "Belum Menikah"),
    ("married", "Menikah"),
    ("divorced", "Cerai"),
]

EDUCATION_CHOICES = [
    ("primary", "Dasar (SD/SMP)"),
    ("secondary", "Menengah (SMA/SMK)"),
    ("tertiary", "Tinggi (Diploma/Sarjana)"),
    ("unknown", "Tidak Diketahui"),
]

YES_NO_CHOICES = [
    ("no", "Tidak"),
    ("yes", "Ya"),
]

CONTACT_CHOICES = [
    ("cellular", "Ponsel"),
    ("telephone", "Telepon Kabel"),
    ("unknown", "Tidak Diketahui"),
]

MONTH_CHOICES = [
    ("jan", "Januari"),
    ("feb", "Februari"),
    ("mar", "Maret"),
    ("apr", "April"),
    ("may", "Mei"),
    ("jun", "Juni"),
    ("jul", "Juli"),
    ("aug", "Agustus"),
    ("sep", "September"),
    ("oct", "Oktober"),
    ("nov", "November"),
    ("dec", "Desember"),
]

POUTCOME_CHOICES = [
    ("unknown", "Tidak Diketahui"),
    ("other", "Lainnya"),
    ("failure", "Gagal"),
    ("success", "Berhasil"),
]

class NasabahPredictionForm(forms.Form):
    age = forms.IntegerField(label="Usia", min_value=18, max_value=100, initial=35)
    job = forms.ChoiceField(label="Pekerjaan", choices=JOB_CHOICES, initial="management")
    marital = forms.ChoiceField(label="Status Pernikahan", choices=MARITAL_CHOICES, initial="married")
    education = forms.ChoiceField(label="Pendidikan", choices=EDUCATION_CHOICES, initial="tertiary")
    balance = forms.IntegerField(label="Saldo (Balance)", min_value=-10000, max_value=200000, initial=1500)
    default = forms.ChoiceField(label="Gagal Bayar Kredit", choices=YES_NO_CHOICES, initial="no")
    housing = forms.ChoiceField(label="Pinjaman Rumah", choices=YES_NO_CHOICES, initial="no")
    loan = forms.ChoiceField(label="Pinjaman Pribadi", choices=YES_NO_CHOICES, initial="no")
    contact = forms.ChoiceField(label="Kontak", choices=CONTACT_CHOICES, initial="cellular")
    day = forms.IntegerField(label="Tanggal Kontak", min_value=1, max_value=31, initial=15)
    month = forms.ChoiceField(label="Bulan Kontak", choices=MONTH_CHOICES, initial="may")
    duration = forms.IntegerField(label="Durasi Panggilan (detik)", min_value=0, max_value=5000, initial=180)
    campaign = forms.IntegerField(label="Jumlah Kontak Kampanye Ini", min_value=1, max_value=60, initial=2)
    pdays = forms.IntegerField(label="Hari Sejak Kontak Sebelumnya", min_value=-1, max_value=999, initial=-1)
    previous = forms.IntegerField(label="Jumlah Kontak Sebelumnya", min_value=0, max_value=300, initial=0)
    poutcome = forms.ChoiceField(label="Riwayat Kampanye Sebelumnya", choices=POUTCOME_CHOICES, initial="unknown")