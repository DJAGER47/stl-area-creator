#!/usr/bin/env python3
"""
Скрипт для генерации STL модели маршрута из GPX файла.
- wpt точки отображаются как круглые столбики
- линии маршрута имеют толщину 100 метров
"""

import argparse
import copy
import math
import sys
import tracemalloc
import xml.etree.ElementTree as ET

import numpy as np
from pyproj import Transformer
from shapely.geometry import LineString, MultiPolygon, Point
from shapely.ops import unary_union
from shapely import contains_xy
from scipy.spatial import Delaunay

import myLib
import mesh_utils

logger = myLib.logger

def parse_gpx(gpx_file):
    """Парсит GPX файл и извлекает wpt точки и трек"""
    ns = {'gpx': 'http://www.topografix.com/GPX/1/1'}
    
    tree = ET.parse(gpx_file)
    root = tree.getroot()
    
    # Извлекаем wpt точки
    wpt_points = []
    for wpt in root.findall('.//gpx:wpt', ns):
        lat = float(wpt.get('lat'))
        lon = float(wpt.get('lon'))
        name = wpt.find('gpx:name', ns)
        name_text = name.text if name is not None else ""
        wpt_points.append({'lat': lat, 'lon': lon, 'name': name_text})
    
    # Извлекаем точки трека
    track_points = []
    for trkpt in root.findall('.//gpx:trkpt', ns):
        lat = float(trkpt.get('lat'))
        lon = float(trkpt.get('lon'))
        track_points.append((lat, lon))
    
    return wpt_points, track_points


def build_footprint_mesh(footprint, transformer_inv, add_height=0.0, interior_step=None):
    """Строит вершины и грани для полигона (footprint) — верхняя поверхность с рельефом.

    Универсальная функция для wpt-точек, треков и объединённых полигонов.
    Векторизованная фильтрация треугольников через shapely.vectorized.contains.

    Параметры:
      footprint: shapely Polygon/MultiPolygon — полигон следа
      transformer_inv: Transformer UTM→WGS84 для получения высот
      add_height: добавка к высоте (метры)
      interior_step: шаг внутренней сетки (метры). Если None — адаптивный max_dim/20.

    Возвращает:
      (vertices, faces) — np.ndarray (N, 3) и (M, 3)
      или (None, None) если пусто
    """
    # 1. Точки контура: внешний + внутренние (дыры)
    boundary_coords = np.array(footprint.exterior.coords[:-1])
    hole_coords_list = [np.array(ring.coords[:-1]) for ring in footprint.interiors]
    all_boundary = np.vstack([boundary_coords] + hole_coords_list) if hole_coords_list else boundary_coords

    # 2. Внутренняя сетка
    minx, miny, maxx, maxy = footprint.bounds
    if interior_step is None:
        max_dim = max(maxx - minx, maxy - miny)
        step = max_dim / 20
    else:
        step = interior_step

    x_vals = np.arange(minx + step / 2, maxx, step)
    y_vals = np.arange(miny + step / 2, maxy, step)
    if len(x_vals) > 0 and len(y_vals) > 0:
        xx, yy = np.meshgrid(x_vals, y_vals)
        grid_pts = np.column_stack([xx.ravel(), yy.ravel()])
        # Векторизованная фильтрация через shapely.contains_xy
        mask = contains_xy(footprint, grid_pts[:, 0], grid_pts[:, 1])
        interior_pts = grid_pts[mask]
    else:
        interior_pts = np.empty((0, 2))

    all_xy = np.vstack([all_boundary, interior_pts]) if len(interior_pts) > 0 else all_boundary.copy()
    total_n = len(all_xy)

    # 3. Delaunay + векторизованная фильтрация треугольников
    tri = Delaunay(all_xy)
    centroids = all_xy[tri.simplices].mean(axis=1)
    mask = contains_xy(footprint, centroids[:, 0], centroids[:, 1])
    valid_simplices = tri.simplices[mask]

    if len(valid_simplices) == 0:
        return None, None

    # 4. Высоты (get_elevation по одной точке — цикл неизбежен)
    elevations = np.zeros(total_n)
    for idx, (vx, vy) in enumerate(all_xy):
        lon_v, lat_v = transformer_inv.transform(vx, vy)
        h = myLib.elevation_data.get_elevation(lat_v, lon_v)
        if h is None:
            h = 0
        h += add_height
        if h < 0:
            h = 0
        elevations[idx] = h

    # 5. Вершины (только верхняя поверхность, z=elevation)
    vertices = np.column_stack([all_xy, elevations])
    faces = valid_simplices  # уже (M, 3)

    return vertices, faces


def generate_route_stl(gpx_file, output_file, wpt_radius, track_thickness, overlay_distance=None, add_height=0.0):
    """Генерирует STL модель маршрута из GPX файла
    
    Args:
        gpx_file: Путь к GPX файлу
        output_file: Путь для сохранения STL файла
        wpt_radius: Радиус столбиков для wpt точек (метры)
        track_thickness: Толщина линии маршрута (метры)
        overlay_distance: Если задано, нижняя подложка повторяет форму верхнего контура и опускается на это расстояние (метры)
        add_height: Константное добавление высоты (метры) ко всем точкам модели. 0.0 — выключено
    """
    with myLib.Timer("GPX parsing"):
        wpt_points, track_points = parse_gpx(gpx_file)
        logger.info(f"Found {len(wpt_points)} waypoints and {len(track_points)} track points")

    # transformer_inv создаётся один раз и переиспользуется
    transformer_inv = Transformer.from_crs(myLib.UTM, myLib.WGS84, always_xy=True)

    if overlay_distance is not None:
        logger.info(f"{'Overlay mode':<50} Enabled (distance: {overlay_distance}m)")

        # В overlay-режиме создаём единый полигон из wpt и track
        with myLib.Timer("Unified mesh creation"):
            transformer = Transformer.from_crs(myLib.WGS84, myLib.UTM, always_xy=True)

            # Полигоны для wpt-точек
            wpt_polygons = []
            for wpt in wpt_points:
                cx, cy = transformer.transform(wpt['lon'], wpt['lat'])
                wpt_polygons.append(Point(cx, cy).buffer(wpt_radius, resolution=16))

            # Полигон для трека
            track_polygon = None
            if len(track_points) >= 2:
                xy_points = [transformer.transform(lon, lat) for lat, lon in track_points]
                line = LineString(xy_points)
                track_polygon = line.buffer(track_thickness / 2, resolution=16)
                if isinstance(track_polygon, MultiPolygon):
                    track_polygon = unary_union(track_polygon)

            all_polygons = wpt_polygons.copy()
            if track_polygon is not None:
                all_polygons.append(track_polygon)

            if not all_polygons:
                logger.error("No polygons to build mesh")
                return

            unified_footprint = unary_union(all_polygons)
            if isinstance(unified_footprint, MultiPolygon):
                unified_footprint = unary_union(unified_footprint)

            unified_vertices, unified_faces = build_footprint_mesh(
                unified_footprint, transformer_inv, add_height=add_height
            )

            if unified_vertices is None:
                logger.error("Failed to create unified mesh")
                return

            logger.info(f"Unified vertices: {len(unified_vertices)}, faces: {len(unified_faces)}")

        with myLib.Timer("STL mesh creation"):
            # Масштабируем координаты
            unified_vertices = myLib.scale_elevation(unified_vertices)

            # Создаём полноценный 3D-объект через mesh_utils.build_volume_mesh:
            # 1) Верхняя поверхность (рельеф)
            # 2) Нижняя поверхность (копия рельефа, смещённая вниз)
            # 3) Боковые стены по граничным рёбрам
            offset_mm = overlay_distance * myLib.SCALE
            top_z = unified_vertices[:, 2]
            bottom_z = np.maximum(top_z - offset_mm, 0)

            combined_mesh = mesh_utils.build_volume_mesh(
                top_xy=unified_vertices[:, :2],
                top_z=top_z,
                bottom_z=bottom_z,
                faces=unified_faces,
            )
    else:
        # Обычный режим: отдельные меши для wpt и track
        transformer = Transformer.from_crs(myLib.WGS84, myLib.UTM, always_xy=True)

        with myLib.Timer("WPT cylinders creation"):
            mesh_parts = []
            for wpt in wpt_points:
                cx, cy = transformer.transform(wpt['lon'], wpt['lat'])
                footprint = Point(cx, cy).buffer(wpt_radius, resolution=32)
                v, f = build_footprint_mesh(
                    footprint, transformer_inv,
                    add_height=add_height, interior_step=wpt_radius / 3,
                )
                if v is None:
                    continue
                v = myLib.scale_elevation(v)
                m = mesh_utils.build_volume_mesh(
                    top_xy=v[:, :2], top_z=v[:, 2], bottom_z=0.0, faces=f,
                )
                mesh_parts.append(m)
            logger.info(f"WPT meshes: {len(mesh_parts)}")

        with myLib.Timer("Track mesh creation"):
            track_mesh = None
            if len(track_points) >= 2:
                xy_points = [transformer.transform(lon, lat) for lat, lon in track_points]
                line = LineString(xy_points)
                footprint = line.buffer(track_thickness / 2, resolution=16)
                if isinstance(footprint, MultiPolygon):
                    footprint = unary_union(footprint)
                v, f = build_footprint_mesh(
                    footprint, transformer_inv,
                    add_height=add_height, interior_step=track_thickness / 3,
                )
                if v is not None:
                    logger.info(f"Track vertices: {len(v)}, faces: {len(f)}")
                    v = myLib.scale_elevation(v)
                    track_mesh = mesh_utils.build_volume_mesh(
                        top_xy=v[:, :2], top_z=v[:, 2], bottom_z=0.0, faces=f,
                    )
                else:
                    logger.info("Track mesh is empty")

        with myLib.Timer("STL mesh creation"):
            if track_mesh is not None:
                mesh_parts.append(track_mesh)

            if not mesh_parts:
                logger.error("No mesh data to save")
                return

            combined_mesh = mesh_utils.combine_meshes(mesh_parts)

    with myLib.Timer("STL saving"):
        mesh_utils.save_stl(combined_mesh, output_file)
        logger.info(f"Saved STL to {output_file}")


def main():
    tracemalloc.start()
    
    parser = argparse.ArgumentParser(
        description="Генератор STL модели маршрута из GPX файла",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument('-i', '--input',
                        type=str,
                        default="path.gpx",
                        help="Путь к GPX файлу")
    parser.add_argument('-o', '--output',
                        type=str,
                        default="stl/route.stl",
                        help="Путь для сохранения STL файла")
    parser.add_argument('--wpt-radius',
                        type=float,
                        default=700,
                        help="Радиус столбиков для wpt точек (метры)")
    parser.add_argument('--track-thickness',
                        type=float,
                        default=500,
                        help="Толщина линии маршрута (метры)")
    parser.add_argument('--overlay',
                        type=float,
                        default=None,
                        help="Режим наложения: нижняя подложка повторяет форму верхнего контура и опускается на указанное расстояние (метры)")
    parser.add_argument('--add-height',
                        type=float,
                        default=0.0,
                        help="Константное добавление высоты (метры) ко всем точкам модели. По умолчанию выключено (0.0)")
    args = parser.parse_args()
    
    with myLib.Timer("Total generation"):
        generate_route_stl(
            args.input,
            args.output,
            args.wpt_radius,
            args.track_thickness,
            args.overlay,
            args.add_height
        )
    
    size, peak = tracemalloc.get_traced_memory()
    logger.info(f"{'Memory usage':<50} {size/1024:>7.1f} KB")
    logger.info(f"{'Peak memory usage':<50} {peak/1024:>7.1f} KB")


if __name__ == "__main__":
    main()
