# Данные

**Студент:** Данияров Алихан

## Источник

Датасет Дзена: <https://www.dropbox.com/s/5ugsinj434yzmu6/zen_dataset.tar.gz?dl=0> (архив `zen_dataset.tar.gz`, 763 МБ).

Состав архива:

| файл | содержимое |
|---|---|
| `user_ratings.gz` | CSV: `userId`, `trainRatings`, `testRatings`; оценки в виде словарей `{itemId: 0/1}` |
| `item_meta.gz` | CSV: `itemId`, `title`, `content` |
| `item_counts.csv` | счётчики объектов (в работе не используется) |

## Подготовка

Из папки `hw2/`:

```bash
mkdir -p data && cd data
curl -L -o zen_dataset.tar.gz "https://www.dropbox.com/s/5ugsinj434yzmu6/zen_dataset.tar.gz?dl=1"
tar xzf zen_dataset.tar.gz      # создаст data/zen_dataset/
cd ..
```

При первом запуске ноутбук разбирает `user_ratings.gz` в длинную таблицу
(`userId, itemId, rating, split`) и кеширует её в `data/zen_dataset/cache/*.parquet`
(около 40 секунд). Папки `data/` и `artifacts/` в git не попадают.

## Размер данных

Используется полный датасет, подвыборка не понадобилась.

| | взаимодействий | пользователей | объектов | доля оценок 1 |
|---|---|---|---|---|
| train | 42 185 503 | 75 910 | 104 503 | 13.7% |
| test | 9 324 073 | 75 910 | 104 503 | 12.4% |

У всех объектов есть метаданные; пары (пользователь, объект) в train и test не пересекаются.
Фильтрация (каталог, исключённые пользователи и цели) описана и посчитана в `experiments.ipynb`, раздел 2.
