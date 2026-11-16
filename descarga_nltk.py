import os
import ssl
import nltk

try:
    _create_unverified_https_context = ssl._create_unverified_context
except AttributeError:
    pass
else:
    ssl._create_default_https_context = _create_unverified_https_context

ruta_local = os.path.join(os.path.dirname(os.path.abspath(__file__)), "nltk_data")
os.makedirs(ruta_local, exist_ok=True)
nltk.data.path.insert(0, ruta_local)
nltk.download('stopwords', download_dir=ruta_local)
nltk.download('punkt', download_dir=ruta_local)
nltk.download('punkt_tab', download_dir=ruta_local)

from nltk.corpus import stopwords
stop_words = set(stopwords.words('spanish'))
