# ML5. Деревья решений и ансамбли

## Датасет

[Don'tGetKicked Competition](https://www.kaggle.com/competitions/DontGetKicked/data)

## Задания

1. **Загрузка и разбиение данных**
   - Скачать данные с соревнования Don'tGetKicked
   - Разбить данные по полю `PurchDate`: первые 33% — train, средние 33% — validation, последние 33% — test
   - Препроцессинг категориальных переменных с помощью LabelEncoder/OneHotEncoder (с учётом утечки данных)

2. **Реализация DecisionTree Classifier и Regressor**
   - Создать класс `Node` для узла дерева
   - Реализовать `DecisionTreeClassifier` с критерием Джини и параметром `max_depth`
   - Реализовать `DecisionTreeRegressor` с MSE
   - Методы: `fit`, `predict`, `predict_proba`

3. **Проверка DecisionTreeClassifier**
   - Достичь Gini >= 0.1 на validation

4. **Сравнение с sklearn**
   - Сравнить свою реализацию с `sklearn.tree.DecisionTreeClassifier`

5. **Реализация RandomForestClassifier**
   - Реализовать бэггинг над решающими деревьями
   - Достичь Gini >= 0.15 на validation
   - Поддержка фиксированного random seed

6. **Реализация GBDTClassifier**
   - Атрибуты: `max_depth`, `number_of_trees`, `max_features`
   - Вычисление градиента бинарной кросс-энтропии
   - Инкрементальное обучение деревьев

7. **Сравнение библиотек**
   - Обучить LightGBM, Catboost, XGBoost
   - Настроить гиперпараметры
   - Сравнить результаты, изучить особенности (categorical features в Catboost, DART mode в XGBoost)

8. **Анализ лучшей модели**
   - Проверить Gini на train/validation/test
   - Определить наличие переобучения

9. **Бонус: ExtraTreesClassifier***
   - Достичь Gini >= 0.12 на validation

## Реализация

### ml5_lib.py

Библиотека с реализацией всех алгоритмов:

- `DT_node` — класс узла дерева решений
- `BaseDecisionTree` — базовый класс дерева решений
- `DTC` (DecisionTreeClassifier) — классификатор на основе дерева решений с критерием Джини
- `DTR` (DecisionTreeRegressor) — регрессор на основе дерева решений с MSE
- `BaseRandomForest` — базовый класс случайного леса
- `RandomForestClassifier` — классификатор на основе случайного леса
- `RandomForestRegressor` — регрессор на основе случайного леса
- `data_train_test_split()` — функция разбиения данных по дате
- `gini()` — функция вычисления индекса Джини
- `roc_auc()` — функция вычисления ROC AUC

### ml5.ipynb

Jupyter-ноутбук с:

- Загрузкой и исследованием данных
- Разбиением данных на train/validation/test с помощью `data_train_test_split()`
- Созданием препроцессинг-пайплайна (категориальные и числовые признаки)
- Обучением и оценкой моделей
- Сравнением собственных реализаций с библиотечными

