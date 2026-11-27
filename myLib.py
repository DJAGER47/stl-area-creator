"""
Общая библиотека для генерации STL моделей из геоданных.
Содержит общие функции для работы с высотами, геометрией и STL.
"""

import logging
import math
import time

import geopandas as gpd
import numpy as np
import trimesh
from OSMPythonTools.nominatim import Nominatim
from OSMPythonTools.overpass import Overpass, overpassQueryBuilder
from pyproj import Transformer
from scipy.spatial import Delaunay, cKDTree
from shapely.geometry import MultiPolygon, Point, Polygon, shape

import srtm
import copernicus
import mesh_utils

# Константы
SCALE = 0.001 #0.0003
WATER_SETBACK = 10 * 1000  # 10 км от воды
WGS84 = 'EPSG:4326'
UTM = 'EPSG:32646'
REDUCE = 0.10  # mm

# Выбор источника данных высот: 'srtm' или 'copernicus'
ELEVATION_SOURCE = 'copernicus'

if ELEVATION_SOURCE == 'copernicus':
    elevation_data = copernicus.get_data(local_cache_dir="data/tmp_cache_copernicus")
else:
    elevation_data = srtm.get_data(local_cache_dir="data/tmp_cache")

# Настройка логирования
logging.basicConfig(
    level=logging.INFO,
    format='%(message)s',
    handlers=[logging.StreamHandler()]
)
logger = logging.getLogger(__name__)


class Timer:
    """Класс для измерения времени выполнения операций"""
    def __init__(self, name: str = None):
        self.name = name or "Operation"
        self._start = None
        self._lap = None

    def __enter__(self):
        self._start = time.perf_counter()
        self._lap = self._start
        return self

    def __exit__(self, *args):
        total = time.perf_counter() - self._start
        logger.info(f"{self.name:<50} {total:>7.2f}s")


def func(x_values):
    """Логарифмическая функция для масштабирования высот"""
    return np.log2(x_values * 0.005 + 1)

def calculate_h(h_values):
    return func(h_values) / func(6000) * 15 #25

def scale_elevation(elevations):
    """Масштабирование высот"""
    adjusted_elevations = [(x * SCALE, y * SCALE, calculate_h(h)) for (x, y, h) in elevations]
    return np.array(adjusted_elevations)

def frange(start, stop, step):
    """Генератор диапазона с плавающей точкой"""
    while start < stop:
        yield start
        start += step


def GetHeight(points, step, water=None):
    """
    Получает высоту для точек с возможностью поиска ближайших значений
    и учетом отступа от воды
    """
    find = [
        (0, -step),
        (0, step),
        (-step, 0),
        (step, 0),
        (-step, -step),
        (-step, step),
        (step, -step),
        (step, step),
    ]

    transformer = Transformer.from_crs(UTM, WGS84, always_xy=True)
    points_utm = points
    points_wgs84 = [transformer.transform(lon, lat) for (lon, lat) in points]

    new_points = []
    for i, (lon_utm, lat_utm) in enumerate(points_utm):
        # Учет отступа от воды
        coef = 1
        if water is not None and len(water) > 0:
            point = Point(lon_utm, lat_utm)
            mins_dist = [point.distance(area) for area in water]
            min_dist = min(mins_dist)[0]
            coef = min(min_dist, WATER_SETBACK) / WATER_SETBACK

        lon_wgs84 = points_wgs84[i][0]
        lat_wgs84 = points_wgs84[i][1]
        
        h = elevation_data.get_elevation(lat_wgs84, lon_wgs84)

        # Поиск ближайшего значения высоты, если текущее None
        index = 0
        multy = 1
        while h is None:
            lon_utm = points_utm[i][0] + multy * find[index][0]
            lat_utm = points_utm[i][1] + multy * find[index][1]
            lon_tmp, lat_tmp = transformer.transform(lon_utm, lat_utm)
            h = elevation_data.get_elevation(lat_tmp, lon_tmp)
            index += 1
            if len(find) == index:
                index = 0
                multy += 1

        if h < 0:
            logger.info(f"h < 0: {h}")
            h = 0
        new_points.append((points_utm[i][0], points_utm[i][1], h * coef))

    return new_points


def filter_height_points(points, step_m, threshold=0.3):
    """
    Векторизованная фильтрация точек высот через KD-Tree.
    
    Параметры:
    - points: список точек [(x, y, z), ...]
    - step_m: шаг сетки в метрах
    - threshold: порог отклонения от медианы (0.3 = 30%)
    
    Возвращает:
    - отфильтрованные точки
    - статистику фильтрации {'filtered_count': int, 'total_count': int}
    
    Производительность: один векторизованный запрос tree.query для всех точек,
    цикл остаётся только для вычисления медианы по малым массивам соседей.
    """
    if len(points) == 0:
        return [], {'filtered_count': 0, 'total_count': 0}
    
    points_array = np.array(points, dtype=np.float64)
    coords = points_array[:, :2]
    heights = points_array[:, 2]
    
    tree = cKDTree(coords)
    search_radius = step_m * 1.5
    
    # Векторизованный запрос: ищем до 9 соседей для каждой точки
    # (8 соседей + сама точка)
    distances, indices = tree.query(coords, k=9, distance_upper_bound=search_radius)
    
    filtered_heights = heights.copy()
    filtered_count = 0
    
    n = len(points)
    for i in range(n):
        # Соседи для точки i (исключаем саму точку — distance==0)
        neighbor_idx = indices[i]
        # Отбираем валидные индексы (не inf) и не саму точку
        valid = (distances[i] < np.inf) & (distances[i] > 0)
        neighbor_indices = neighbor_idx[valid]
        
        if len(neighbor_indices) < 3:
            continue
        
        neighbor_heights = heights[neighbor_indices]
        median_height = np.median(neighbor_heights)
        
        if median_height > 0:
            deviation = abs(heights[i] - median_height) / median_height
            if deviation > threshold:
                filtered_heights[i] = median_height
                filtered_count += 1
    
    filtered_points = np.column_stack([coords, filtered_heights])
    stats = {'filtered_count': filtered_count, 'total_count': len(points)}
    return filtered_points.tolist(), stats


def circle_points(cx, cy, radius, num_points):
    """Создает точки круга с заданным центром, радиусом и количеством точек"""
    points = []
    for i in range(num_points):
        angle = 2 * math.pi * i / num_points
        x = cx + radius * math.cos(angle)
        y = cy + radius * math.sin(angle)
        points.append((x, y))
    return points


def get_city_coordinates(obl_name):
    """Получает координаты городов в области через OSM API"""
    overpass = Overpass()
    nominatim = Nominatim()

    # Находим ID области при помощи Nominatim
    # - admin_level=2 - страна
    # - admin_level=4 - регион/область
    # - admin_level=6 - район
    # - admin_level=8 - поселения.
    area = nominatim.query(obl_name, featuretype='relation', adminLevel=4)
    areaId = area.areaId()

    # Создаем запрос для Overpass API
    query = overpassQueryBuilder(
        area=areaId,
        elementType='node',
        selector='place~"city|town"',
        includeGeometry=False
    )

    # Выполняем запрос и обрабатываем результат
    result = overpass.query(query)

    # Извлечение и печать всех найденных городов
    print(f"Количество городов {len(result.elements())}")
    return result.elements()


def make_city_stl(city_data, step):
    """Создает STL модели для городов (через trimesh/mesh_utils)"""
    wgs2utm = Transformer.from_crs(WGS84, UTM, always_xy=True)
    utm2wgs = Transformer.from_crs(UTM, WGS84, always_xy=True)

    stl_city = list()
    for city in city_data:
        print(city.tags().get('name'))  # Отображаем название

        centr = wgs2utm.transform(city.lon(), city.lat())
        points_utm = circle_points(centr[0], centr[1], 5000, 20)
        points_wgs = [utm2wgs.transform(x, y) for (x, y) in points_utm]
        circle = GetHeight(points_wgs, step)
        circle = [(x1, y1, h2) for (x1, y1), (x2, y2, h2) in zip(points_utm, circle)]

        max_z = max(circle, key=lambda x: x[2])[2]
        circle_bot = np.array(scale_elevation([(x, y, 0) for (x, y, _) in circle]))
        circle_top = np.array(scale_elevation([(x, y, max_z + 100) for (x, y, _) in circle]))

        tri = Delaunay(circle_bot[:, :2])

        bot_mesh = mesh_utils.vertices_faces_to_trimesh(circle_bot, tri.simplices)
        top_mesh = mesh_utils.vertices_faces_to_trimesh(circle_top, tri.simplices)

        wall_mesh = wall_stl(circle_bot, circle_top)
        stl_city.append(combined_stl(top_mesh, wall_mesh, bot_mesh))

    return stl_city


def multy_to_polygon(geometry, src):
    """Преобразует геометрию в полигоны и преобразует в UTM"""
    sum_poligons = []
    for multi in geometry:
        if isinstance(multi, MultiPolygon):
            for polygon in multi.geoms:
                sum_poligons.append(polygon)
        else:
            sum_poligons.append(multi)

    geo = gpd.GeoDataFrame({'geometry': sum_poligons})
    geo.set_crs(src, inplace=True)
    geo = geo.to_crs(UTM)
    return geo


def bypass_polygon(geo, step):
    """Обходит полигон с заданным шагом"""
    contour = geo.exterior
    length = contour.length
    points_on_contour = []

    distance = 0
    while distance < length:
        point = contour.interpolate(distance)
        points_on_contour.append(Point(point.x, point.y))
        distance += step

    return points_on_contour


def make_contour(geo_simply, step_m):
    """Создает контур из геометрии"""
    with Timer("Contour creation"):
        contour_raw = [bypass_polygon(poly, step_m) for poly in geo_simply.geometry]
        contour = []
        for poly in contour_raw:
            if len(poly) > 50:
                p = Polygon(poly)
                minx, miny, maxx, maxy = p.bounds
                full_point_x = int((maxx - minx) / step_m)
                if full_point_x > 0:
                    contour.append(p)
    return contour


def make_mesh(contour, step_m):
    """Создает сетку точек внутри контура (векторизованно через numpy)"""
    mesh_points = [[] for _ in range(len(contour))]
    with Timer("Mesh generation"):
        for i, polygon in enumerate(contour):
            minx, miny, maxx, maxy = polygon.bounds
            # Векторизованная генерация сетки
            x_vals = np.arange(minx, maxx, step_m)
            y_vals = np.arange(miny, maxy, step_m)
            if len(x_vals) == 0 or len(y_vals) == 0:
                continue
            xx, yy = np.meshgrid(x_vals, y_vals)
            points = [Point(x, y) for x, y in zip(xx.ravel(), yy.ravel())]
            mesh_points[i] = points
    return mesh_points


def filter_mesh(contour, mesh_points):
    """Фильтрует точки сетки, оставляя те, что внутри или на границе контура.

    Использует contains_xy на буферизованном полигоне (polygon.buffer(tol)) —
    включает точки, лежащие ровно на границе, чтобы край триангуляции доходил
    до контура и не было щели.
    """
    try:
        from shapely import contains_xy
    except ImportError:
        contains_xy = None
    mesh_inside = []
    with Timer("Mesh filtering"):
        for i, polygon in enumerate(contour):
            if len(mesh_points[i]) == 0:
                mesh_inside.append(gpd.GeoDataFrame({'geometry': []}))
                continue
            coords = np.array([(p.x, p.y) for p in mesh_points[i]])
            # Небольшой буфер включает граничные точки (covers-семантика)
            poly_buf = polygon.buffer(1e-6)
            if contains_xy is not None:
                mask = contains_xy(poly_buf, coords[:, 0], coords[:, 1])
            else:
                mask = np.array([poly_buf.contains(Point(c)) for c in coords])
            inside_points = [Point(x, y) for x, y in coords[mask]]
            mesh_inside.append(gpd.GeoDataFrame({'geometry': inside_points}))
    return mesh_inside


def area_stl(contour, my_mesh):
    """Создает поверхность области (векторизованно через trimesh).

    Использует contains_xy на буферизованном полигоне — включает треугольники,
    чей центроид лежит на границе, чтобы край поверхности доходил до контура.
    """
    with Timer("Area STL generation"):
        polygon = Polygon(contour).buffer(1e-6)
        # Delaunay по my_mesh[:, :2], фильтр треугольников по polygon
        tri_area = Delaunay(my_mesh[:, :2])
        # Векторизованная фильтрация: центроиды треугольников внутри полигона
        centroids = my_mesh[tri_area.simplices][:, :, :2].mean(axis=1)
        try:
            from shapely import contains_xy
            mask = contains_xy(polygon, centroids[:, 0], centroids[:, 1])
        except ImportError:
            mask = np.array([polygon.contains(Point(c)) for c in centroids])
        valid_faces = tri_area.simplices[mask]
        return mesh_utils.vertices_faces_to_trimesh(my_mesh, valid_faces)


def wall_stl(contour, contour_zero):
    """Создает стенки STL (векторизованно)"""
    with Timer("Wall STL generation"):
        assert len(contour_zero) == len(contour)
        n = len(contour_zero)
        # contour_zero — нижний слой (индексы 0..n-1), contour — верхний (n..2n-1)
        i = np.arange(n - 1)
        # Два треугольника на каждый сегмент
        faces_1 = np.column_stack([i + 1, n + i, n + i + 1])  # [i+1, n+i, n+i+1]
        faces_2 = np.column_stack([i, i + 1, n + i])          # [i, i+1, n+i]
        # Замыкающий сегмент (последний → первый)
        close_1 = np.array([[0, 2 * n - 1, n]])
        close_2 = np.array([[n - 1, 0, 2 * n - 1]])
        all_faces = np.vstack([faces_1, faces_2, close_1, close_2])
        all_vertices = np.vstack([contour_zero, contour])
        return mesh_utils.vertices_faces_to_trimesh(all_vertices, all_faces)


def bottom_stl(contour_zero):
    """Создает дно STL (векторизованно)"""
    with Timer("Bottom STL generation"):
        polygon = Polygon(contour_zero).buffer(0)
        tri_bottom = Delaunay(contour_zero[:, :2])
        # Векторизованная фильтрация
        centroids = contour_zero[tri_bottom.simplices][:, :, :2].mean(axis=1)
        try:
            from shapely import contains_xy
            mask = contains_xy(polygon, centroids[:, 0], centroids[:, 1])
        except ImportError:
            mask = np.array([polygon.contains(Point(c)) for c in centroids])
        valid_faces = tri_bottom.simplices[mask]
        return mesh_utils.vertices_faces_to_trimesh(contour_zero, valid_faces)


def _dedup_vertices_xy(points_xy, tol=1e-7):
    """Дедуплицирует 2D-точки (N,2) по координатам XY с точностью tol.
    Возвращает (unique_points, inverse_index) — inverse_index[i] даёт индекс
    уникальной точки, соответствующей исходной точке i."""
    keys = np.round(points_xy / tol).astype(np.int64)
    # Кодируем пару (x,y) в одно int64-ключ для уникальности
    keys_encoded = keys[:, 0].astype(np.int64) * np.int64(2_000_000_001) + keys[:, 1].astype(np.int64)
    _, inverse, counts = np.unique(keys_encoded, return_inverse=True, return_counts=True)
    unique_idx = np.empty(len(np.unique(keys_encoded)), dtype=np.int64)
    # Первый раз встречающийся индекс для каждого уникального ключа
    seen = {}
    for i, k in enumerate(keys_encoded):
        if k not in seen:
            seen[k] = i
    unique_points = points_xy[np.array(list(seen.values()))]
    return unique_points, inverse


def build_volume_from_contour_mesh(contour_top, mesh_top, contour_zero,
                                   overlay_distance_mm=None):
    """Строит замкнутый объёмный меш на едином наборе вершин (контур + сетка).

    Решает главную причину разрывов: верх, низ и стенки используют общие
    вершины, а триангуляция верхней поверхности включает точки контура,
    поэтому край поверхности доходит до границы, по которой строятся стенки.

    Args:
        contour_top: np.ndarray (N_c, 3) — контурные точки верхней поверхности (масштабированные)
        mesh_top: np.ndarray (N_m, 3) — точки сетки верхней поверхности (масштабированные)
        contour_zero: np.ndarray (N_c, 3) — контурные точки нижней поверхности (масштабированные)
        overlay_distance_mm: если задано, нижняя поверхность = верхняя - offset (по Z)

    Returns:
        trimesh.Trimesh — замкнутый объёмный меш (верх + низ + стенки)
    """
    with Timer("Volume mesh generation"):
        # 1. Объединяем контур + сетка в единый массив вершин (XY)
        all_xy = np.vstack([contour_top[:, :2], mesh_top[:, :2]])
        all_z_top = np.concatenate([contour_top[:, 2], mesh_top[:, 2]])

        # 2. Дедупликация по XY (контурные точки могут совпадать с сеточными)
        unique_xy, inverse = _dedup_vertices_xy(all_xy)
        # Агрегируем Z по уникальным вершинам (берём первую встреченную)
        n_unique = len(unique_xy)
        z_top_unique = np.empty(n_unique, dtype=np.float64)
        seen_z = {}
        for i, inv in enumerate(inverse):
            if inv not in seen_z:
                seen_z[inv] = all_z_top[i]
        for inv in seen_z:
            z_top_unique[inv] = seen_z[inv]

        # 3. Триангуляция Delaunay по объединённым уникальным XY
        # Буфер 1e-6 включает граничные точки (covers-семантика через contains_xy)
        polygon = Polygon(contour_top[:, :2]).buffer(1e-6)
        tri = Delaunay(unique_xy)
        centroids = unique_xy[tri.simplices].mean(axis=1)
        try:
            from shapely import contains_xy
            mask = contains_xy(polygon, centroids[:, 0], centroids[:, 1])
        except ImportError:
            mask = np.array([polygon.contains(Point(c)) for c in centroids])
        valid_faces = tri.simplices[mask]

        if len(valid_faces) == 0:
            logger.warning("No valid faces after triangulation — empty mesh")
            return trimesh.Trimesh()

        # 4. Нижние высоты
        if overlay_distance_mm is not None:
            z_bottom_unique = np.maximum(z_top_unique - overlay_distance_mm, 0.0)
        else:
            # contour_zero соответствует контурным точкам; для сеточных —
            # берём их же высоту как плоское дно не имеет смысла,
            # поэтому дно = минимальная высота верха (плоское основание)
            z_bottom_unique = np.full(n_unique, z_top_unique.min(), dtype=np.float64)
            # Для контурных вершин берём высоту из contour_zero
            # Сопоставляем contour_zero XY с unique_xy
            cz_xy = contour_zero[:, :2]
            _, cz_inv = _dedup_vertices_xy(np.vstack([unique_xy, cz_xy]))
            # Индексы contour_zero в unique_xy (после дедупликации)
            cz_indices = cz_inv[n_unique:]
            z_bottom_unique[cz_indices] = contour_zero[:, 2]

        # 5. Строим замкнутый объёмный меш на общих вершинах
        mesh = mesh_utils.build_volume_mesh(
            top_xy=unique_xy,
            top_z=z_top_unique,
            bottom_z=z_bottom_unique,
            faces=valid_faces,
        )
        return mesh


def combined_stl(area, wall, bottom):
    """Объединяет несколько STL мешей в один (через trimesh)"""
    with Timer("STL combination"):
        return mesh_utils.combine_meshes([area, wall, bottom])


def _log_mesh_validation(mesh, part_idx=None):
    """Логирует валидность меша: watertight, winding, количество boundary-рёбер."""
    try:
        n_verts = len(mesh.vertices)
        n_faces = len(mesh.faces)
        watertight = bool(mesh.is_watertight)
        winding = bool(mesh.is_winding_consistent)
        # Количество открытых рёбер (принадлежащих ровно одному треугольнику)
        edges = mesh.edges_sorted
        if len(edges) > 0:
            _, counts = np.unique(edges, axis=0, return_counts=True)
            boundary_count = int(np.sum(counts == 1))
        else:
            boundary_count = 0
        tag = f"part {part_idx+1}" if part_idx is not None else "mesh"
        logger.info(f"{'Mesh validation [' + tag + ']':<50} "
                    f"verts={n_verts} faces={n_faces} "
                    f"watertight={watertight} winding={winding} "
                    f"boundary_edges={boundary_count}")
        if not watertight and boundary_count > 0:
            logger.warning(f"Mesh [{tag}] has {boundary_count} open edges — "
                           f"possible gaps/holes remain")
    except Exception as e:
        logger.warning(f"Mesh validation failed: {e}")


def vertices_faces_to_mesh(vertices, faces):
    """Преобразует вершины и грани в STL меш (через trimesh)"""
    return mesh_utils.vertices_faces_to_trimesh(vertices, faces)


def make_stl_obl(utm_contour, utm_mesh, utm_contour_zero, overlay_distance=None):
    """Создает STL модели для области
    
    Args:
        utm_contour: Контурные точки (верхняя поверхность)
        utm_mesh: Внутренняя сетка (верхняя поверхность)
        utm_contour_zero: Контурные точки (нижняя поверхность). В режиме overlay
            передаётся как None — нижний контур формируется здесь, после scale_elevation,
            чтобы смещение по Z не искажалось логарифмическим calculate_h.
        overlay_distance: Если задано, нижняя поверхность копирует верхнюю и смещается вниз на это расстояние (в метрах)
    """
    list_stl = []
    offset_mm = overlay_distance * SCALE if overlay_distance is not None else None

    count_stl = len(utm_contour)
    with Timer("Full STL generation"):
        for i in range(count_stl):
            with Timer(f"STL part {i+1}"):
                contour_scaled = scale_elevation(utm_contour[i])
                area_scaled = scale_elevation(utm_mesh[i])

                if overlay_distance is not None:
                    contour_zero_scaled = contour_scaled.copy()
                    contour_zero_scaled[:, 2] = contour_zero_scaled[:, 2] - offset_mm
                    contour_zero_scaled[:, 2] = np.maximum(contour_zero_scaled[:, 2], 0)
                else:
                    contour_zero_scaled = scale_elevation(utm_contour_zero[i])

                logger.info(f"Contour: {len(utm_contour[i])} points | "
                            f"Area: {len(utm_mesh[i])} points | "
                            f"Zero: {len(contour_zero_scaled)} points")

                min_h = min(area_scaled, key=lambda x: x[2])[2]
                max_h = max(area_scaled, key=lambda x: x[2])[2]
                logger.info(f"Height range: {min_h:.2f}mm - {max_h:.2f}mm | "
                            f"Difference: {max_h - min_h:.2f}mm")

                # Единый замкнутый объёмный меш на общих вершинах (контур + сетка).
                # Решает проблему разрывов: верх, низ и стенки используют общие
                # вершины, а триангуляция включает точки контура.
                mesh = build_volume_from_contour_mesh(
                    contour_top=contour_scaled,
                    mesh_top=area_scaled,
                    contour_zero=contour_zero_scaled,
                    overlay_distance_mm=offset_mm,
                )

                # Сливаем дублирующиеся вершины и закрываем рёбра
                if len(mesh.vertices) > 0:
                    # process() сливает дублирующиеся вершины и удаляет
                    # вырожденные грани; merge_vertices() — дополнительная
                    # дедупликация для гарантии замкнутости рёбер
                    mesh = mesh.process()
                    mesh.merge_vertices()
                    # fix_normals() делает направление нормалей согласованным
                    # (все наружу) — важно для печати и визуализации.
                    # Опционально: требует networkx, если нет — пропускаем
                    # (слайсеры 3D-печати сами переворачивают нормали).
                    try:
                        mesh.fix_normals()
                    except Exception as e:
                        logger.info(f"fix_normals skipped: {e}")
                    _log_mesh_validation(mesh, part_idx=i)

                list_stl.append(mesh)
    return list_stl
