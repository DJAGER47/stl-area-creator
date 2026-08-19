# -*- coding: utf-8 -*-
"""
Скрипт для загрузки лесных массивов и зелёных насаждений и фильтрации по контуру
из contour.geojson.

Источником данных служит OpenStreetMap (Overpass API). Загружаются:
  - леса: natural=wood, natural=forest, landuse=forest
  - зелёные насаждения: landuse=grass, landuse=meadow, natural=grassland,
    natural=scrub, natural=heath, landuse=recreation_ground, landuse=village_green

Результат сохраняется в forest_contour.geojson в проекции WGS84.
"""

import argparse
import geopandas as gpd
from shapely.geometry import shape, mapping
from OSMPythonTools.overpass import Overpass
import matplotlib.pyplot as plt
import logging
import sys
import os

# Добавляем корневую директорию в путь для импорта myLib
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import myLib

# Добавляем директорию скрипта в путь для импорта geo_utils
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from geo_utils import (
    bbox_cache_path, load_from_cache, save_to_cache,
    get_contour_bounds, filter_by_contour,
    generalize_geometries, smooth_geometry_chaikin,
)

# Настройка логирования
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def download_forest_from_osm(min_lon: float, min_lat: float,
                             max_lon: float, max_lat: float,
                             use_cache: bool = True) -> gpd.GeoDataFrame:
    """
    Загружает лесные массивы и зелёные насаждения из OpenStreetMap через
    Overpass API по bounding box.

    Args:
        min_lon: Минимальная долгота
        min_lat: Минимальная широта
        max_lon: Максимальная долгота
        max_lat: Максимальная широта
        use_cache: Использовать кеш (по умолчанию True)

    Returns:
        GeoDataFrame с лесными и зелёными объектами (WGS84)
    """
    cache_path = bbox_cache_path("forest_osm", min_lon, min_lat, max_lon, max_lat)

    # Пробуем загрузить из кеша
    if use_cache:
        cached = load_from_cache(cache_path)
        if cached is not None:
            return cached

    logger.info("Загрузка лесных массивов и зелени из OpenStreetMap (Overpass API)")

    overpass = Overpass()

    # Запрос: леса и зелёные насаждения внутри bounding box.
    # Заголовок [out:json][timeout:...] добавляет сам OSMPythonTools.
    query = f"""
    (
      way["natural"="wood"]({min_lat},{min_lon},{max_lat},{max_lon});
      relation["natural"="wood"]({min_lat},{min_lon},{max_lat},{max_lon});
      way["natural"="forest"]({min_lat},{min_lon},{max_lat},{max_lon});
      relation["natural"="forest"]({min_lat},{min_lon},{max_lat},{max_lon});
      way["landuse"="forest"]({min_lat},{min_lon},{max_lat},{max_lon});
      relation["landuse"="forest"]({min_lat},{min_lon},{max_lat},{max_lon});
      way["landuse"="grass"]({min_lat},{min_lon},{max_lat},{max_lon});
      relation["landuse"="grass"]({min_lat},{min_lon},{max_lat},{max_lon});
      way["landuse"="meadow"]({min_lat},{min_lon},{max_lat},{max_lon});
      relation["landuse"="meadow"]({min_lat},{min_lon},{max_lat},{max_lon});
      way["natural"="grassland"]({min_lat},{min_lon},{max_lat},{max_lon});
      relation["natural"="grassland"]({min_lat},{min_lon},{max_lat},{max_lon});
      way["natural"="scrub"]({min_lat},{min_lon},{max_lat},{max_lon});
      relation["natural"="scrub"]({min_lat},{min_lon},{max_lat},{max_lon});
      way["natural"="heath"]({min_lat},{min_lon},{max_lat},{max_lon});
      relation["natural"="heath"]({min_lat},{min_lon},{max_lat},{max_lon});
      way["landuse"="recreation_ground"]({min_lat},{min_lon},{max_lat},{max_lon});
      relation["landuse"="recreation_ground"]({min_lat},{min_lon},{max_lat},{max_lon});
      way["landuse"="village_green"]({min_lat},{min_lon},{max_lat},{max_lon});
      relation["landuse"="village_green"]({min_lat},{min_lon},{max_lat},{max_lon});
    );
    out geom;
    """

    logger.info("Выполнение запроса к Overpass API...")
    result = overpass.query(query)
    elements = result.elements()
    logger.info(f"Получено {len(elements)} элементов из OSM")

    features = []
    for element in elements:
        try:
            geometry = element.geometry()
            if geometry is None:
                continue
            geom = shape(geometry)
            if geom.is_empty:
                continue

            tags = element.tags() or {}
            props = {
                'osm_id': element.id(),
                'osm_type': element.type(),
                'name': tags.get('name', ''),
                'natural': tags.get('natural', ''),
                'landuse': tags.get('landuse', ''),
            }
            features.append({'type': 'Feature', 'properties': props,
                             'geometry': mapping(geom)})
        except Exception as e:
            logger.warning(f"Не удалось обработать элемент {element.id()}: {e}")
            continue

    if not features:
        logger.warning("Не найдено лесных и зелёных объектов в OSM для заданного bbox")
        return gpd.GeoDataFrame()

    gdf = gpd.GeoDataFrame.from_features(features, crs=myLib.WGS84)
    logger.info(f"Сформировано {len(gdf)} лесных и зелёных объектов")

    # Сохраняем в кеш
    if use_cache:
        save_to_cache(gdf, cache_path)

    return gdf


def visualize_results(contour_gdf: gpd.GeoDataFrame,
                      forest_gdf: gpd.GeoDataFrame,
                      filtered_forest: gpd.GeoDataFrame,
                      simplified_forest: gpd.GeoDataFrame = None,
                      output_file: str = "forest_in_contour.png"):
    """
    Визуализирует контур и лесные/зелёные объекты.

    Неупрощённые объекты выводятся с alpha=0.1, упрощённые — поверх них.

    Args:
        contour_gdf: GeoDataFrame с контуром
        forest_gdf: GeoDataFrame со всеми объектами
        filtered_forest: GeoDataFrame с отфильтрованными (неупрощёнными) объектами
        simplified_forest: GeoDataFrame с упрощёнными объектами (опционально)
        output_file: Имя файла для сохранения визуализации
    """
    fig, ax = plt.subplots(figsize=(12, 10))

    # Неупрощённые объекты — полупрозрачные (alpha=0.1)
    if not forest_gdf.empty:
        forest_gdf.plot(ax=ax, color='lightgreen', edgecolor='green',
                        alpha=0.1, label='Все объекты (неупрощённые)')

    contour_gdf.plot(ax=ax, facecolor='none', edgecolor='red',
                     linewidth=2, linestyle='--', label='Контур')

    # Неупрощённые отфильтрованные объекты — полупрозрачные (alpha=0.1)
    if not filtered_forest.empty:
        filtered_forest.plot(ax=ax, color='darkgreen', edgecolor='darkolivegreen',
                            alpha=0.1, linewidth=1, label='В контуре (неупрощённые)')

    # Упрощённые объекты — чётко поверх
    if simplified_forest is not None and not simplified_forest.empty:
        simplified_forest.plot(ax=ax, color='darkgreen', edgecolor='darkolivegreen',
                               alpha=0.7, linewidth=2, label='В контуре (упрощённые)')

    bounds = contour_gdf.total_bounds
    ax.set_xlim(bounds[0] - 0.1, bounds[2] + 0.1)
    ax.set_ylim(bounds[1] - 0.1, bounds[3] + 0.1)

    ax.set_xlabel('Долгота')
    ax.set_ylabel('Широта')
    ax.set_title('Лесные массивы и зелень внутри контура')
    ax.grid(True, alpha=0.3)
    ax.legend()

    plt.tight_layout()
    plt.show()


def main():
    """
    Основная функция для загрузки и фильтрации лесных массивов и зелени по контуру.
    """
    parser = argparse.ArgumentParser(
        description="Загрузка лесных массивов и зелени по контуру"
    )
    parser.add_argument(
        '--buffer', type=float, default=0.0,
        help='Размер буфера в градусах для объединения близких полигонов '
             'и сглаживания рваных краёв (buffer-in/buffer-out). По умолчанию 0.'
    )
    parser.add_argument(
        '--min-area', type=float, default=0.0,
        help='Минимальная площадь полигона в кв. градусах; меньшие удаляются. '
             'По умолчанию 0 (не фильтровать).'
    )
    parser.add_argument(
        '--simplify', type=float, default=0.0,
        help='Допуск упрощения контура в градусах (алгоритм Дугласа-Пекера). '
             'По умолчанию 0 (не упрощать).'
    )
    parser.add_argument(
        '--smooth', type=int, default=0,
        help='Количество итераций сглаживания Chaikin для получения плавных '
             'кривых. По умолчанию 0 (не сглаживать). Рекомендуется 2-5.'
    )
    parser.add_argument(
        '--no-cache', action='store_true',
        help='Не использовать кеш OSM данных, выполнить новый запрос к Overpass API'
    )
    parser.add_argument(
        '--plot', '-p', action='store_true',
        help='Показать график с контуром и объектами'
    )
    args = parser.parse_args()

    print("=== Поиск лесных массивов и зелени внутри контура ===\n")

    # 1. Загружаем контур
    contour_gdf, bounds = get_contour_bounds("contour.geojson")

    # 2. Загружаем лесные и зелёные объекты из OSM по bounding box контура
    forest_gdf = download_forest_from_osm(
        bounds[0], bounds[1], bounds[2], bounds[3],
        use_cache=not args.no_cache
    )

    if forest_gdf.empty:
        logger.error("Не удалось загрузить данные о лесах и зелени из OpenStreetMap")
        return

    # Убеждаемся, что данные в WGS84
    if forest_gdf.crs != myLib.WGS84:
        logger.info(f"Преобразование объектов из {forest_gdf.crs} в {myLib.WGS84}")
        forest_gdf = forest_gdf.to_crs(myLib.WGS84)

    # 3. Фильтруем по контуру
    filtered_forest = filter_by_contour(forest_gdf, contour_gdf, label="лесных объектов")

    # 3.1 Обобщаем геометрии, если задан хотя бы один параметр
    use_generalize = (args.buffer > 0 or args.min_area > 0 or args.simplify > 0 or args.smooth > 0)
    simplified_forest = None
    if use_generalize:
        simplified_forest = generalize_geometries(
            filtered_forest,
            buffer_size=args.buffer,
            min_area=args.min_area,
            simplify_tolerance=args.simplify,
            smooth_iterations=args.smooth
        )

    # 4. Визуализируем результаты (только если запрошено)
    if args.plot:
        visualize_results(contour_gdf, forest_gdf, filtered_forest, simplified_forest)

    # 5. Сохраняем результаты
    # Если включено упрощение — сохраняем упрощённые, иначе исходные
    result_forest = simplified_forest if simplified_forest is not None else filtered_forest

    if not result_forest.empty:
        output_file = "forest_contour.geojson"
        if result_forest.crs != myLib.WGS84:
            result_forest = result_forest.to_crs(myLib.WGS84)
        result_forest.to_file(output_file, driver='GeoJSON')
        logger.info(f"Лесные массивы и зелень внутри контура сохранены в {output_file} (CRS: {myLib.WGS84})")
    else:
        print("\nЛесные массивы и зелень внутри указанного контура не найдены.")
        print("Возможно, в данном регионе нет растительности или данные OSM неполны.")


if __name__ == "__main__":
    main()
