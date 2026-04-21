import numpy as np
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier

"""Конфигурация"""

DATA_DIR = Path("data")
OUTPUT_FILE = Path("predictions.txt")
CLASSES = ["http", "ftp", "ssh", "dns", "p2p"]
LABELED_FILES = {
    "http": DATA_DIR / "r_http.txt",
    "ftp": DATA_DIR / "r_ftp.txt",
    "ssh": DATA_DIR / "r_ssh.txt",
    "dns": DATA_DIR / "r_dns.txt",
    "p2p": DATA_DIR / "r_p2p.txt",
}
TEST_FILES = [
    DATA_DIR / "test_http.txt",
    DATA_DIR / "test_ftp.txt",
    DATA_DIR / "test_ssh.txt",
    DATA_DIR / "test_dns.txt",
    DATA_DIR / "test_p2p.txt",
]

"""Утилиты"""

def load_file(filepath: Path) -> np.ndarray:
    """Загружает числовые данные из текстового файла в numpy массив."""
    with open(filepath, "r") as f:
        return np.array([list(map(float, line.strip().split())) for line in f if line.strip()])

def extract_features(X: np.ndarray) -> np.ndarray:
    """Извлекает 15 статистических признаков из 512-мерных векторов сетевого трафика."""
    features = []

    # 1. СРЕДНЕЕ
    features.append(np.mean(X, axis=1))
    # 2. СТАНДАРТНОЕ ОТКЛОНЕНИЕ
    features.append(np.std(X, axis=1))
    # 3. МИНИМУМ
    features.append(np.min(X, axis=1))
    # 4. МАКСИМУМ
    features.append(np.max(X, axis=1))
    # 5. РАЗМАХ
    features.append(np.ptp(X, axis=1))
    # 6. АСИММЕТРИЯ
    mean = np.mean(X, axis=1, keepdims=True)
    std = np.std(X, axis=1, keepdims=True) + 1e-8
    centered = X - mean
    skew = np.mean((centered / std) ** 3, axis=1)
    features.append(skew)
    # 7. ЭКСЦЕСС
    kurt = np.mean((centered / std) ** 4, axis=1) - 3
    features.append(kurt)

    # 8-15. СЕГМЕНТНЫЕ ПРИЗНАКИ
    # NOTE IG можно обойтись только этими 8 признаками,
    #      но кол-во параметров сильно не меняется -Илья
    seg_len = X.shape[1] // 4
    for i in range(4):
        seg = X[:, i * seg_len:(i + 1) * seg_len]
        features.append(np.mean(seg, axis=1)) # Cреднее сегмента
        features.append(np.std(seg, axis=1))  # Отклонение сегмента
    
    return np.column_stack(features)

def count_rf_params(model: RandomForestClassifier) -> int:
    """Подсчитывает количество параметров RandomForest."""
    total = 0
    for tree in model.estimators_:
        total += tree.tree_.node_count * 2
    return total

"""Исполнение"""

def main():
    print("1. Загрузка данных...", end="")
    X_labeled = np.vstack([load_file(p) for p in LABELED_FILES.values()])
    y_labeled = np.concatenate([[i] * 50 for i in range(5)])
    print("✔️")

    print("2. Определение признаков...", end="")
    X_train_feat = extract_features(X_labeled)
    X_test = np.vstack([load_file(p) for p in TEST_FILES])
    X_test_feat = extract_features(X_test)
    print("✔️")

    print("3. Обучение...", end="")
    clf = RandomForestClassifier(
        n_estimators=12,
        max_depth=4,
        min_samples_split=5, 
        min_samples_leaf=3,
        random_state=42,
        n_jobs=-1,
    )
    clf.fit(X_train_feat, y_labeled)
    print("✔️")

    print("4. Тестирование...", end="")
    preds = [CLASSES[i] for i in clf.predict(X_test_feat)]
    OUTPUT_FILE.write_text("\n".join(preds).upper())
    print("✔️")

    print("5. Готово.")
    params = count_rf_params(clf)
    train_score = clf.score(X_train_feat, y_labeled)
    print("\n   " + ",\n   ".join([
        f"Признаков: {X_train_feat.shape[1]}",
        f"Параметров: {params}/8191",
        f"Точность: {train_score:.4f}",
    ]) + ".\n")
    print(f"   Результаты сохранены в \"{OUTPUT_FILE}\".")

if __name__ == "__main__":
    main()