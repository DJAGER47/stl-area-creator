# -*- coding: utf-8 -*-
"""
Скрипт для загрузки рек и водоёмов и фильтрации по контуру из contour.geojson.

Источником данных служит OpenStreetMap (Overpass API). Загружаются:
  - реки (линейные объекты: waterway=river/stream/canal)
  - водоёмы (полигональные объекты: natural=water, water=*, waterway=riverbank/dock)

Результат сохраняется в water_contour.geojson в проекции WGS84.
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


def download_water_from_osm(min_lon: float, min_lat: float,
                            max_lon: float, max_lat: float,
                            use_cache: bool = True) -> gpd.GeoDataFrame:
    """
    Загружает реки и водоёмы из OpenStreetMap через Overpass API по bounding box.

    Args:
        min_lon: Минимальная долгота
        min_lat: Минимальная широта
        max_lon: Максимальная долгота
        max_lat: Максимальная широта
        use_cache: Использовать кеш (по умолчанию True)

    Returns:
        GeoDataFrame с водными объектами (WGS84)
    """
    cache_path = bbox_cache_path("water_osm", min_lon, min_lat, max_lon, max_lat)

    # Пробуем загрузить из кеша
    if use_cache:
        cached = load_from_cache(cache_path)
        if cached is not None:
            return cached

    logger.info("Загрузка рек и водоёмов из OpenStreetMap (Overpass API)")

    overpass = Overpass()

    # Запрос: реки (линии) и водоёмы (полигоны) внутри bounding box.
    # Заголовок [out:json][timeout:...] добавляет сам OSMPythonTools.
    query = f"""
    (
      way["waterway"~"river|stream|canal"]({min_lat},{min_lon},{max_lat},{max_lon});
      relation["waterway"~"river|stream|canal"]({min_lat},{min_lon},{max_lat},{max_lon});
      way["natural"="water"]({min_lat},{min_lon},{max_lat},{max_lon});
      relation["natural"="water"]({min_lat},{min_lon},{max_lat},{max_lon});
      way["water"]({min_lat},{min_lon},{max_lat},{max_lon});
      relation["water"]({min_lat},{min_lon},{max_lat},{max_lon});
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
                'waterway': tags.get('waterway', ''),
                'natural': tags.get('natural', ''),
                'water': tags.get('water', ''),
            }
            features.append({'type': 'Feature', 'properties': props,
                             'geometry': mapping(geom)})
        except Exception as e:
            logger.warning(f"Не удалось обработать элемент {element.id()}: {e}")
            continue

    if not features:
        logger.warning("Не найдено водных объектов в OSM для заданного bbox")
        return gpd.GeoDataFrame()

    gdf = gpd.GeoDataFrame.from_features(features, crs=myLib.WGS84)
    logger.info(f"Сформировано {len(gdf)} водных объектов")

    # Сохраняем в кеш
    if use_cache:
        save_to_cache(gdf, cache_path)

    return gdf


def visualize_results(contour_gdf: gpd.GeoDataFrame,
                      water_gdf: gpd.GeoDataFrame,
                      filtered_water: gpd.GeoDataFrame,
                      simplified_water: gpd.GeoDataFrame = None,
                      output_file: str = "water_in_contour.png"):
    """
    Визуализирует контур и водные объекты.

    Неупрощённые объекты выводятся с alpha=0.1, упрощённые — поверх них.

    Args:
        contour_gdf: GeoDataFrame с контуром
        water_gdf: GeoDataFrame со всеми водными объектами
        filtered_water: GeoDataFrame с отфильтрованными (неупрощёнными) объектами
        simplified_water: GeoDataFrame с упрощёнными объектами (опционально)
        output_file: Имя файла для сохранения визуализации
    """
    fig, ax = plt.subplots(figsize=(12, 10))

    # Неупрощённые объекты — полупрозрачные (alpha=0.1)
    if not water_gdf.empty:
        water_gdf.plot(ax=ax, color='lightblue', edgecolor='blue',
                       alpha=0.1, label='Все объекты (неупрощённые)')

    contour_gdf.plot(ax=ax, facecolor='none', edgecolor='red',
                     linewidth=2, linestyle='--', label='Контур')

    # Неупрощённые отфильтрованные объекты — полупрозрачные (alpha=0.1)
    if not filtered_water.empty:
        filtered_water.plot(ax=ax, color='darkblue', edgecolor='navy',
                           alpha=0.1, linewidth=1, label='В контуре (неупрощённые)')

    # Упрощённые объекты — чётко поверх
    if simplified_water is not None and not simplified_water.empty:
        simplified_water.plot(ax=ax, color='darkblue', edgecolor='navy',
                              alpha=0.7, linewidth=2, label='В контуре (упрощённые)')

    bounds = contour_gdf.total_bounds
    ax.set_xlim(bounds[0] - 0.1, bounds[2] + 0.1)
    ax.set_ylim(bounds[1] - 0.1, bounds[3] + 0.1)

    ax.set_xlabel('Долгота')
    ax.set_ylabel('Широта')
    ax.set_title('Реки и водоёмы внутри контура')
    ax.grid(True, alpha=0.3)
    ax.legend()

    plt.tight_layout()
    plt.show()


def main():
    """
    Основная функция для загрузки и фильтрации рек и водоёмов по контуру.
    """
    parser = argparse.ArgumentParser(
        description="Загрузка рек и водоёмов по контуру"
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
        '--no-cache', action='store_true',
        help='Не использовать кеш OSM данных, выполнить новый запрос к Overpass API'
    )
    parser.add_argument(
        '--plot', '-p', action='store_true',
        help='Показать график с контуром и водными объектами'
    )
    args = parser.parse_args()

    print("=== Поиск рек и водоёмов внутри контура ===\n")

    # 1. Загружаем контур
    contour_gdf, bounds = get_contour_bounds("contour.geojson")

    # 2. Загружаем водные объекты из OSM по bounding box контура
    water_gdf = download_water_from_osm(
        bounds[0], bounds[1], bounds[2], bounds[3],
        use_cache=not args.no_cache
    )

    if water_gdf.empty:
        logger.error("Не удалось загрузить данные о реках и водоёмах из OpenStreetMap")
        return

    # Убеждаемся, что данные в WGS84
    if water_gdf.crs != myLib.WGS84:
        logger.info(f"Преобразование водных объектов из {water_gdf.crs} в {myLib.WGS84}")
        water_gdf = water_gdf.to_crs(myLib.WGS84)

    # 3. Фильтруем по контуру
    filtered_water = filter_by_contour(water_gdf, contour_gdf, label="водных объектов")

    # 3.1 Обобщаем геометрии, если задан хотя бы один параметр
    use_generalize = (args.buffer > 0 or args.min_area > 0 or args.simplify > 0)
    simplified_water = None
    if use_generalize:
        simplified_water = generalize_geometries(
            filtered_water,
            buffer_size=args.buffer,
            min_area=args.min_area,
            simplify_tolerance=args.simplify
        )

    # 4. Визуализируем результаты (только если запрошено)
    if args.plot:
        visualize_results(contour_gdf, water_gdf, filtered_water, simplified_water)

    # 5. Сохраняем результаты
    # Если включено упрощение — сохраняем упрощённые, иначе исходные
    result_water = simplified_water if simplified_water is not None else filtered_water

    if not result_water.empty:
        output_file = "water_contour.geojson"
        if result_water.crs != myLib.WGS84:
            result_water = result_water.to_crs(myLib.WGS84)
        result_water.to_file(output_file, driver='GeoJSON')
        logger.info(f"Реки и водоёмы внутри контура сохранены в {output_file} (CRS: {myLib.WGS84})")
    else:
        print("\nРеки и водоёмы внутри указанного контура не найдены.")
        print("Возможно, в данном регионе нет водных объектов или данные OSM неполны.")


if __name__ == "__main__":
    main()
