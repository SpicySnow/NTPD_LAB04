# Laboratorium 04 - Docker i konteneryzacja modelu ML

## 1. Cel cwiczenia
Celem cwiczenia bylo przygotowanie obrazu Docker z aplikacja serwujaca model ML, uruchomienie kontenera, przetestowanie endpointow oraz przygotowanie konfiguracji Docker Compose z dodatkowym serwisem Redis.

W rozwiazaniu wykorzystano:
- Python
- FastAPI
- Uvicorn
- scikit-learn
- LogisticRegression
- Docker
- Docker Compose
- Redis

---

## 2. Przygotowanie aplikacji

Aplikacja bazuje na API z poprzednich zajec. Model **LogisticRegression** jest trenowany podczas startu aplikacji na sztucznie przygotowanym zbiorze z dwiema cechami:
- `feature_1`
- `feature_2`

Aplikacja udostepnia endpointy:
- `/` - podstawowa informacja o API,
- `/health` - status API oraz Redis,
- `/info` - informacje o modelu,
- `/predict` - predykcja modelu,
- `/stats` - licznik wykonanych predykcji przechowywany w Redis.

---

## 3. Przygotowanie srodowiska lokalnego

Projekt ma wlasny plik `pyproject.toml`, dlatego po sklonowaniu repozytorium mozna uruchomic go osobno:

```bash
git clone <adres_repozytorium>
cd NTPD_LAB04
uv sync
```

Uruchomienie lokalne bez Dockera:

```bash
uv run uvicorn app:app --reload
```

API bedzie dostepne pod adresem:

```text
http://127.0.0.1:8000
```

Jesli Redis nie jest uruchomiony lokalnie, aplikacja nadal zwroci predykcje, ale w `/health` status Redis bedzie oznaczony jako `unavailable`.

---

## 4. Plik `requirements.txt`

Do budowy obrazu Docker przygotowano plik `requirements.txt` z bibliotekami:

```text
fastapi
numpy
pydantic
redis
scikit-learn
uvicorn
```

---

## 5. Dockerfile

Plik `Dockerfile`:
- korzysta z oficjalnego obrazu `python:3.12-slim`,
- kopiuje `requirements.txt`,
- instaluje zaleznosci,
- kopiuje plik `app.py`,
- wystawia port `8004`,
- uruchamia aplikacje przez Uvicorn.

Budowa obrazu:

```bash
docker build -t ntpd-lab04-api .
```

Uruchomienie kontenera:

```bash
docker run --rm -p 8004:8004 ntpd-lab04-api
```

Po uruchomieniu kontenera API jest dostepne na hoscie pod adresem `http://127.0.0.1:8004`.

---

## 6. Docker Compose

Plik `docker-compose.yml` uruchamia dwa serwisy:
- `api` - aplikacja FastAPI z modelem ML,
- `redis` - dodatkowy serwis do przechowywania licznika predykcji.

Oba serwisy korzystaja z sieci hosta. W tym trybie aplikacja jest dostepna bez mapowania portow Dockera, a Redis dziala lokalnie na `127.0.0.1:6379`.

Podczas budowania obrazu dla serwisu `api` ustawiono `network: host`, aby instalacja zaleznosci przez `pip` korzystala z konfiguracji sieci hosta.

Uruchomienie:

```bash
docker compose up --build
```

Po uruchomieniu przez Docker Compose API jest dostepne na hoscie pod adresem `http://127.0.0.1:8004`.

Zatrzymanie i usuniecie kontenerow:

```bash
docker compose down
```

Usuniecie kontenerow razem z wolumenem Redis:

```bash
docker compose down -v
```

---

## 7. Konfiguracja aplikacji

Aplikacja korzysta ze zmiennych srodowiskowych:

| Zmienna | Domyslna wartosc | Opis |
|---|---|---|
| `REDIS_HOST` | `localhost` | host Redis |
| `REDIS_PORT` | `6379` | port Redis |
| `REDIS_DB` | `0` | numer bazy Redis |
| `PREDICTION_COUNTER_KEY` | `ntpd_lab04:prediction_count` | klucz licznika predykcji |

W Docker Compose zmienna `REDIS_HOST` ma wartosc `127.0.0.1`, poniewaz oba kontenery korzystaja z tej samej przestrzeni sieciowej hosta.

Wymagane zasoby aplikacji sa niewielkie:
- 1 proces aplikacji FastAPI,
- port `8004` dla API,
- dostep do Redis na porcie `6379`,
- kilkaset MB pamieci na obraz z zaleznosciami scikit-learn.

---

## 8. Testowanie endpointow przez cURL

### 8.1. Endpoint glowny `/`

```bash
curl http://127.0.0.1:8004/
```

Odpowiedz:

```json
{
  "message": "API do serwowania modelu ML jest uruchomione.",
  "docs": "/docs",
  "health": "/health",
  "info": "/info",
  "predict": "/predict",
  "stats": "/stats"
}
```

### 8.2. Endpoint `/health`

```bash
curl http://127.0.0.1:8004/health
```

Przykladowa odpowiedz przy uruchomieniu przez Docker Compose:

```json
{
  "status": "ok",
  "redis": {
    "status": "ok",
    "host": "127.0.0.1",
    "port": 6379
  }
}
```

### 8.3. Endpoint `/info`

```bash
curl http://127.0.0.1:8004/info
```

Odpowiedz:

```json
{
  "model_type": "LogisticRegression",
  "feature_count": 2,
  "features": [
    "feature_1",
    "feature_2"
  ],
  "classes": {
    "0": "low_value",
    "1": "high_value"
  },
  "training_samples": 12,
  "test_accuracy": 1.0,
  "redis_counter_key": "ntpd_lab04:prediction_count"
}
```

### 8.4. Endpoint `/predict`

```bash
curl -X POST http://127.0.0.1:8004/predict \
  -H "Content-Type: application/json" \
  -d '{"feature_1": 4.0, "feature_2": 3.8}'
```

Odpowiedz:

```json
{
  "prediction": 1,
  "prediction_label": "high_value",
  "probabilities": {
    "low_value": 0.0871,
    "high_value": 0.9129
  },
  "prediction_count": 1
}
```

### 8.5. Endpoint `/stats`

```bash
curl http://127.0.0.1:8004/stats
```

Odpowiedz:

```json
{
  "prediction_count": 1,
  "redis": {
    "status": "ok",
    "host": "127.0.0.1",
    "port": 6379
  }
}
```

### 8.6. Walidacja danych

```bash
curl -X POST http://127.0.0.1:8004/predict \
  -H "Content-Type: application/json" \
  -d '{"feature_1": 4.0}'
```

Odpowiedz:

```json
{
  "error": "invalid_input",
  "details": [
    {
      "field": "feature_2",
      "message": "Field required"
    }
  ]
}
```

---

## 9. Tryb produkcyjny

W Dockerfile aplikacja jest uruchamiana przez Uvicorn:

```bash
uvicorn app:app --host 0.0.0.0 --port 8004
```

W praktycznym wdrozeniu nalezaloby dodatkowo skonfigurowac:
- limity CPU i RAM,
- logowanie,
- healthcheck aplikacji,
- bezpieczne zarzadzanie zmiennymi srodowiskowymi,
- osobny storage dla Redis, jesli dane maja byc trwale.

---

## 11. Wnioski

- Docker pozwala uruchomic aplikacje ML w powtarzalnym srodowisku.
- `requirements.txt` jest prostym sposobem instalacji zaleznosci w obrazie.
- Docker Compose ulatwia uruchamianie aplikacji razem z dodatkowym serwisem.
- Redis moze przechowywac prosty stan aplikacji, np. licznik predykcji.
- Testy przez `curl` pozwalaja szybko sprawdzic endpointy kontenera.
