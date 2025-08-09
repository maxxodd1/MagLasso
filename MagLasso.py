bl_info = {
    "name": "Магнитное Лассо Pro",
    "author": "Максим Ефанов",
    "version": (3, 0, 9),  # Увеличена версия для обозначения обновления
    "blender": (4, 5, 0),
    "location": "View3D > Add > Mesh > Magnetic Lasso Pro",
    "description": "Продвинутый инструмент для создания полилиний с магнитной привязкой, несколькими режимами и профессиональными функциями",
    "warning": "",
    "doc_url": "",
    "category": "Add Mesh",
}

import bpy
import bmesh
import gpu
import blf
import math
import time
import json
import os
from gpu_extras.batch import batch_for_shader
from bpy.props import (
    FloatProperty, PointerProperty, BoolProperty,
    EnumProperty, IntProperty, StringProperty
)
from mathutils import Vector, Matrix
from mathutils.kdtree import KDTree
from mathutils.geometry import intersect_line_plane
from collections import deque
import traceback
from bpy_extras.view3d_utils import region_2d_to_origin_3d, region_2d_to_vector_3d, location_3d_to_region_2d


# --- Утилиты ---

def units_mm_to_m(mm_val):
    """Конвертирует миллиметры в метры."""
    return mm_val / 1000.0


def units_m_to_mm(m_val):
    """Конвертирует метры в миллиметры."""
    return m_val * 1000.0


def get_view_ray(context, event):
    """Получает начало и направление луча из камеры через курсор мыши."""
    region = context.region
    rv3d = context.region_data

    if not region or not rv3d:
        return None, None

    coord = (event.mouse_region_x, event.mouse_region_y)
    origin = region_2d_to_origin_3d(region, rv3d, coord)
    direction = region_2d_to_vector_3d(region, rv3d, coord).normalized()

    return origin, direction


def _get_other_mesh_objects(context, exclude_object):
    """Получает список других видимых меш-объектов для привязки."""
    other_objects = []

    objects_to_iterate = context.view_layer.objects
    print(f"DEBUG: _get_other_mesh_objects: Всего объектов в слое: {len(objects_to_iterate)}")  # DEBUG

    for obj in objects_to_iterate:
        print(f"DEBUG: Проверяем объект: {obj.name}, тип: {obj.type}, видимый: {obj.visible_get()}, скрытый: {obj.hide_get()}")  # DEBUG
        if (obj != exclude_object and
                obj.type == 'MESH' and
                obj.visible_get() and
                not obj.hide_get() and
                obj.data):
            other_objects.append(obj)
            print(f"DEBUG: Добавлен объект для привязки: {obj.name}")  # DEBUG

    print(f"DEBUG: _get_other_mesh_objects: Итого объектов для привязки: {len(other_objects)}")  # DEBUG
    return other_objects


def _closest_point_on_line_segment(point, line_start, line_end):
    """
    Находит ближайшую точку на отрезке к заданной точке.
    Реализация аналогична mathutils.geometry.closest_point_on_line_segment.
    """
    segment_vec = line_end - line_start
    segment_len_sq = segment_vec.length_squared

    if segment_len_sq == 0:
        return line_start

        # Проекция точки на линию, содержащую отрезок
    t = (point - line_start).dot(segment_vec) / segment_len_sq

    # Ограничиваем t в пределах [0, 1] для отрезка
    if t < 0.0:
        return line_start
    elif t > 1.0:
        return line_end
    else:
        return line_start + t * segment_vec


# --- Менеджер истории ---

class PathHistory:
    """Управление историей с возможностью отмены/повтора."""

    def __init__(self, max_size=100):
        self.states = deque(maxlen=max_size)
        self.current_index = -1

    def push_state(self, vertices, edges):
        """Сохраняет текущее состояние."""
        # Удаляем все состояния после текущего индекса
        while len(self.states) > self.current_index + 1:
            self.states.pop()

        # Добавляем новое состояние
        state = {
            'vertices': [v.co.copy() for v in vertices],
            'edges': [(e.verts[0].index, e.verts[1].index) for e in edges]
        }
        self.states.append(state)
        self.current_index += 1

    def undo(self):
        """Возвращает предыдущее состояние."""
        if self.current_index > 0:
            self.current_index -= 1
            return self.states[self.current_index]
        return None

    def redo(self):
        """Возвращает следующее состояние."""
        if self.current_index < len(self.states) - 1:
            self.current_index += 1
            return self.states[self.current_index]
        return None

    def clear(self):
        """Очищает историю."""
        self.states.clear()
        self.current_index = -1


# --- Предсказатель привязки ---

class SmartSnapPredictor:
    """Предсказывает следующую точку привязки на основе паттерна."""

    def __init__(self):
        self.pattern_buffer = deque(maxlen=10)

    def update(self, point):
        """Обновляет буфер паттерна."""
        self.pattern_buffer.append(point)

    def predict_next(self):
        """Предсказывает следующую вероятную точку."""
        if len(self.pattern_buffer) < 2:
            return None

        points = list(self.pattern_buffer)

        # Анализируем направление и расстояние
        if self._is_linear_pattern(points):
            return self._predict_linear(points)
        elif self._is_arc_pattern(points):
            return self._predict_arc(points)

        return None

    def _is_linear_pattern(self, points):
        """Проверяет, движемся ли по прямой."""
        if len(points) < 3:
            return False

        vectors = []
        for i in range(1, len(points)):
            vectors.append((points[i] - points[i - 1]).normalized())

        # Проверяем параллельность векторов
        for i in range(1, len(vectors)):
            if vectors[i].dot(vectors[i - 1]) < 0.95:  # ~18 градусов
                return False
        return True

    def _predict_linear(self, points):
        """Предсказывает следующую точку на прямой."""
        direction = (points[-1] - points[-2]).normalized()
        avg_dist = sum((points[i] - points[i - 1]).length
                       for i in range(1, len(points))) / (len(points) - 1)
        return points[-1] + direction * avg_dist

    def _is_arc_pattern(self, points):
        """Проверяет, движемся ли по дуге."""
        # Упрощённая проверка на дугу
        return len(points) >= 3 and not self._is_linear_pattern(points)

    def _predict_arc(self, points):
        """Предсказывает следующую точку на дуге."""
        # Упрощённое предсказание для дуги
        if len(points) < 3:
            return None

        v1 = points[-2] - points[-3]
        v2 = points[-1] - points[-2]

        # Экстраполируем изменение направления
        angle_change = v1.angle(v2) if v1.length > 0 and v2.length > 0 else 0

        # Поворачиваем последний вектор на тот же угол
        rotation = Matrix.Rotation(angle_change, 4, v1.cross(v2).normalized())
        next_vector = rotation @ v2

        return points[-1] + next_vector


# --- Пост-обработчик пути ---

class PathPostProcessor:
    """Пост-обработка созданного пути."""

    @staticmethod
    def smooth_path(points, iterations=2, factor=0.5):
        """Сглаживание пути алгоритмом Лапласа."""
        if len(points) < 3:
            return points

        smooth_points = [p.copy() for p in points]

        for _ in range(iterations):
            new_points = []
            for i, point in enumerate(smooth_points):
                if i == 0 or i == len(smooth_points) - 1:
                    new_points.append(point)
                else:
                    prev_point = smooth_points[i - 1]
                    next_point = smooth_points[i + 1]
                    smoothed = point.lerp((prev_point + next_point) * 0.5, factor)
                    new_points.append(smoothed)
            smooth_points = new_points

        return smooth_points

    @staticmethod
    def simplify_path(points, tolerance=0.01):
        """Упрощение пути алгоритмом Дугласа-Пекера."""
        if len(points) < 3:
            return points

        def perpendicular_distance(point, line_start, line_end):
            """Расстояние от точки до линии."""
            line_vec = line_end - line_start
            point_vec = point - line_start
            line_len = line_vec.length

            if line_len == 0:
                return point_vec.length

            line_unitvec = line_vec / line_len
            proj_length = point_vec.dot(line_unitvec)

            if proj_length < 0.0:
                return point_vec.length
            elif proj_length > line_len:
                return (point - line_end).length
            else:
                proj_point = line_start + line_unitvec * proj_length
                return (point - proj_point).length

        # Находим точку с максимальным отклонением
        max_dist = 0
        max_index = 0

        for i in range(1, len(points) - 1):
            dist = perpendicular_distance(points[i], points[0], points[-1])
            if dist > max_dist:
                max_dist = dist
                max_index = i

        # Рекурсивно упрощаем
        if max_dist > tolerance:
            left = PathPostProcessor.simplify_path(points[:max_index + 1], tolerance)
            right = PathPostProcessor.simplify_path(points[max_index:], tolerance)
            return left[:-1] + right
        else:
            return [points[0], points[-1]]

    @staticmethod
    def resample_path(points, target_distance):
        """Пересэмплирует путь с равномерным расстоянием между точками."""
        if len(points) < 2:
            return points

        resampled = [points[0]]
        accumulated_dist = 0

        for i in range(1, len(points)):
            segment_vec = points[i] - points[i - 1]
            segment_length = segment_vec.length

            if segment_length == 0:
                continue

            segment_dir = segment_vec / segment_length

            while accumulated_dist + segment_length >= target_distance:
                # Добавляем точку на нужном расстоянии
                dist_to_add = target_distance - accumulated_dist
                new_point = points[i - 1] + segment_dir * dist_to_add
                resampled.append(new_point)

                # Обновляем накопленное расстояние
                segment_length -= dist_to_add
                points[i - 1] = new_point
                accumulated_dist = 0

            accumulated_dist += segment_length

        # Добавляем последнюю точку, если она достаточно далеко
        if accumulated_dist > target_distance * 0.5:
            resampled.append(points[-1])

        return resampled


# --- Менеджер пресетов ---

class PresetManager:
    """Управление пресетами настроек."""

    @staticmethod
    def get_presets_dir():
        """Возвращает директорию для пресетов."""
        return bpy.utils.user_resource(
            'SCRIPTS',
            path="magnetic_lasso_presets",
            create=True
        )

    @staticmethod
    def save_preset(name, props):
        """Сохраняет текущие настройки как пресет."""
        preset_data = {
            'name': name,
            'max_snap_distance': props.max_snap_distance,
            'min_vertex_distance': props.min_vertex_distance,
            'draw_visuals': props.draw_visuals,
            'close_loop_on_finish': props.close_loop_on_finish,
            'drawing_mode': props.drawing_mode,
            'auto_smooth': props.auto_smooth,
            'smooth_factor': props.smooth_factor,
            'simplify_tolerance': props.simplify_tolerance,
            'timestamp': time.time()
        }

        filepath = os.path.join(PresetManager.get_presets_dir(), f"{name}.json")
        with open(filepath, 'w') as f:
            json.dump(preset_data, f, indent=2)

    @staticmethod
    def load_preset(name, props):
        """Загружает пресет."""
        filepath = os.path.join(PresetManager.get_presets_dir(), f"{name}.json")

        if not os.path.exists(filepath):
            return False

        try:
            with open(filepath, 'r') as f:
                data = json.load(f)

            # Применяем настройки
            for key, value in data.items():
                if hasattr(props, key):
                    setattr(props, key, value)

            return True
        except:
            return False

    @staticmethod
    def list_presets():
        """Возвращает список доступных пресетов."""
        presets_dir = PresetManager.get_presets_dir()
        presets = []

        for filename in os.listdir(presets_dir):
            if filename.endswith('.json'):
                presets.append(filename[:-5])

        return presets


# --- Свойства аддона ---

class MagneticLassoProperties(bpy.types.PropertyGroup):
    """Расширенные свойства инструмента."""

    # Основные настройки
    max_snap_distance: FloatProperty(
        name="Макс. дистанция привязки (мм)",
        description="Максимальный радиус в миллиметрах для привязки к вершинам, рёбрам или граням других объектов",
        default=600.0, min=0.0, soft_max=2000.0,
        precision=1, step=10
    )
    min_vertex_distance: FloatProperty(
        name="Мин. расстояние вершины (мм)",
        description="Минимальное расстояние в миллиметрах между создаваемыми вершинами",
        default=5.0, min=0.0, soft_max=1000.0,
        precision=1, step=5
    )

    # Визуализация
    draw_visuals: BoolProperty(
        name="Отображать вспомогательные визуализации",
        description="Показывать визуальные подсказки, такие как радиус привязки и предсказанные точки",
        default=True
    )
    show_snap_radius: BoolProperty(
        name="Показывать радиус привязки",
        description="Отображать круг, показывающий текущий радиус привязки",
        default=True
    )
    show_minimap: BoolProperty(
        name="Показывать мини-карту",
        description="Отображать мини-карту пути в углу экрана",
        default=False
    )
    show_angle_guides: BoolProperty(
        name="Показывать угловые направляющие",
        description="Отображать направляющие для угловой привязки",
        default=False
    )

    # Режимы рисования
    drawing_mode: EnumProperty(
        name="Режим рисования",
        items=[
            ('MAGNETIC', "Магнитный", "Привязка к вершинам, рёбрам и граням других объектов", 'SNAP_VERTEX', 0),
            ('FREEHAND', "Свободная рука", "Рисование без привязки к объектам", 'BRUSH_DATA', 1),
            ('EDGE_SLIDE', "По рёбрам", "Движение вдоль рёбер текущего объекта (экспериментально)", 'SNAP_EDGE', 2),
            ('SURFACE', "По поверхности", "Проекция на поверхность других объектов (экспериментально)", 'SNAP_FACE', 3),
            ('PLANAR', "Планарный", "Рисование в фиксированной плоскости (экспериментально)", 'AXIS_SIDE', 4),
        ],
        default='MAGNETIC'
    )

    # Поведение
    close_loop_on_finish: BoolProperty(
        name="Замыкать контур при завершении",
        description="Автоматически соединять первую и последнюю точки при завершении рисования",
        default=False
    )
    auto_smooth: BoolProperty(
        name="Авто-сглаживание",
        description="Автоматически сглаживать созданный путь",
        default=False
    )
    smooth_factor: FloatProperty(
        name="Коэффициент сглаживания",
        description="Степень сглаживания пути",
        default=0.5, min=0.0, max=1.0, precision=2
    )
    smooth_iterations: IntProperty(
        name="Итерации сглаживания",
        description="Количество итераций сглаживания",
        default=2, min=1, max=10
    )

    # Упрощение
    auto_simplify: BoolProperty(
        name="Авто-упрощение",
        description="Автоматически упрощать путь (уменьшать количество вершин)",
        default=False
    )
    simplify_tolerance: FloatProperty(
        name="Допуск упрощения (мм)",
        description="Допуск для алгоритма упрощения пути (мм)",
        default=10.0, min=0.1, max=100.0, precision=1
    )

    # Привязка
    snap_to_edges: BoolProperty(
        name="Привязка к рёбрам",
        description="Включить привязку к рёбрам других объектов в режиме 'Магнитный'",
        default=True
    )
    snap_to_faces: BoolProperty(
        name="Привязка к граням",
        description="Включить привязку к граням других объектов в режиме 'Магнитный'",
        default=False
    )
    use_angle_snap: BoolProperty(
        name="Угловая привязка",
        description="Привязка точек к определённым углам относительно предыдущей точки",
        default=False
    )
    angle_snap_increment: FloatProperty(
        name="Шаг угла привязки (градусы)",
        description="Интервал для угловой привязки в градусах",
        default=45.0, min=1.0, max=90.0
    )

    # Отладка
    debug_mode: BoolProperty(
        name="Режим отладки",
        description="Временный режим для диагностики проблем (игнорирует ограничения привязки)",
        default=False
    )

    # Адаптивность
    adaptive_density: BoolProperty(
        name="Адаптивная плотность",
        description="Автоматически регулировать плотность точек в зависимости от кривизны",
        default=False
    )
    corner_detection: BoolProperty(
        name="Обнаружение углов",
        description="Автоматическое определение острых углов для более точной привязки",
        default=False
    )
    corner_angle_threshold: FloatProperty(
        name="Порог угла (градусы)",
        description="Угол, при котором считается, что обнаружен угол",
        default=30.0, min=5.0, max=90.0
    )

    # Предсказание
    use_prediction: BoolProperty(
        name="Использовать предсказание",
        description="Использовать интеллектуальное предсказание следующей точки",
        default=False
    )

    # Модификаторы
    auto_solidify: BoolProperty(
        name="Авто-твердотельность",
        description="Автоматически добавлять модификатор 'Твердотельность' (Solidify) к созданному объекту",
        default=False
    )
    solidify_thickness: FloatProperty(
        name="Толщина твердотельности (мм)",
        description="Толщина для модификатора 'Твердотельность'",
        default=10.0, min=0.1, max=100.0
    )

    # Текущий пресет
    current_preset: StringProperty(
        name="Текущий пресет",
        description="Имя текущего загруженного или сохраненного пресета настроек",
        default=""
    )


# --- UI Панель ---

class VIEW3D_PT_magnetic_lasso_panel(bpy.types.Panel):
    """Расширенная панель в боковой панели 3D View."""
    bl_label = "Магнитное Лассо Pro"
    bl_idname = "VIEW3D_PT_magnetic_lasso_pro"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = 'Tool'
    bl_order = 0  # Показывать вверху категории

    def draw(self, context):
        layout = self.layout
        props = context.scene.magnetic_lasso_props

        # Большая кнопка запуска вверху
        col = layout.column()
        col.scale_y = 2.0
        col.operator("object.magnetic_lasso_pro",
                     text="▶ ЗАПУСТИТЬ МАГНИТНОЕ ЛАССO",
                     icon='CURVE_PATH')

        layout.separator()

        # Пресеты
        box = layout.box()
        box.label(text="Пресеты", icon='PRESET')
        row = box.row(align=True)
        row.operator("magnetic_lasso.preset_menu", text=props.current_preset or "Выбрать пресет")
        row.operator("magnetic_lasso.preset_save", text="", icon='ADD')

        # Режим рисования
        box = layout.box()
        box.label(text="Режим рисования", icon='BRUSH_DATA')
        box.prop(props, "drawing_mode", text="")

        # Настройки привязки
        box = layout.box()
        box.label(text="Привязка", icon='SNAP_ON')
        col = box.column(align=True)
        col.prop(props, "max_snap_distance")
        col.prop(props, "min_vertex_distance")
        col.separator()
        # Эти свойства теперь влияют на режим 'MAGNETIC'
        row = col.row(align=True)
        row.prop(props, "snap_to_edges", text="Рёбра", toggle=True)
        row.prop(props, "snap_to_faces", text="Грани", toggle=True)
        col.separator()
        col.prop(props, "use_angle_snap")
        if props.use_angle_snap:
            col.prop(props, "angle_snap_increment")

        # Обработка пути
        box = layout.box()
        box.label(text="Обработка пути", icon='MODIFIER')
        col = box.column(align=True)
        col.prop(props, "auto_smooth")
        if props.auto_smooth:
            col.prop(props, "smooth_factor")
            col.prop(props, "smooth_iterations")
        col.separator()
        col.prop(props, "auto_simplify")
        if props.auto_simplify:
            col.prop(props, "simplify_tolerance")

        # Адаптивность
        box = layout.box()
        box.label(text="Адаптивность", icon='AUTO')
        col = box.column(align=True)
        col.prop(props, "adaptive_density")
        col.prop(props, "corner_detection")
        if props.corner_detection:
            col.prop(props, "corner_angle_threshold")
        col.prop(props, "use_prediction")

        # Визуализация
        box = layout.box()
        box.label(text="Визуализация", icon='HIDE_OFF')
        col = box.column(align=True)
        col.prop(props, "draw_visuals")
        if props.draw_visuals:
            col.prop(props, "show_snap_radius")
            col.prop(props, "show_angle_guides")
            col.prop(props, "show_minimap")

        # Дополнительно
        box = layout.box()
        box.label(text="Дополнительно", icon='PREFERENCES')
        col = box.column(align=True)
        col.prop(props, "debug_mode", text="🐛 Режим отладки")
        col.prop(props, "close_loop_on_finish")
        col.prop(props, "auto_solidify")
        if props.auto_solidify:
            col.prop(props, "solidify_thickness")

        # Подсказка
        layout.separator()
        box = layout.box()
        box.scale_y = 0.8
        box.label(text="Горячие клавиши:", icon='KEYINGSET')
        box.label(text="• F3 → поиск 'Магнитное Лассо'")
        box.label(text="• Shift+A → Магнитное Лассо Pro")


# --- Основной модальный оператор ---

class OBJECT_OT_magnetic_lasso_pro(bpy.types.Operator):
    """Продвинутый инструмент «Магнитное лассо» для создания путей с магнитной привязкой"""
    bl_idname = "object.magnetic_lasso_pro"
    bl_label = "Магнитное Лассо Pro"
    bl_description = "Создаёт полилинию с магнитной привязкой к вершинам других объектов"
    bl_options = {'REGISTER', 'UNDO'}

    def _build_vertex_kdtree(self, context):
        """Строит KD-дерево из всех видимых вершин других меш-объектов.
        Хранит ссылки на объекты и индексы вершин в отдельном словаре.
        """
        total_verts = 0
        for obj in self.other_snap_objects:
            if obj.data:
                total_verts += len(obj.data.vertices)

        if total_verts == 0:
            self.vertex_kdtree = None
            self.kdtree_data_map = {}  # Очищаем, если нет вершин
            print("DEBUG: KDTree не построен, нет объектов для привязки.")  # DEBUG
            return

        self.vertex_kdtree = KDTree(total_verts)
        self.kdtree_data_map = {}  # Словарь для хранения данных по индексу KDTree
        kdtree_index = 0
        print(f"DEBUG: Строим KDTree для {total_verts} вершин")  # DEBUG
        for obj in self.other_snap_objects:
            if not obj.data:
                continue
            mw = obj.matrix_world
            print(f"DEBUG: Добавляем {len(obj.data.vertices)} вершин из объекта {obj.name}")  # DEBUG
            for i, vert in enumerate(obj.data.vertices):
                world_co = mw @ vert.co
                self.vertex_kdtree.insert(world_co, kdtree_index)  # Только координата и индекс
                self.kdtree_data_map[kdtree_index] = (obj, i)  # Сохраняем данные отдельно
                print(f"DEBUG: Вершина KDTree[{kdtree_index}]: {world_co}")  # DEBUG
                kdtree_index += 1
        self.vertex_kdtree.balance()
        print(f"DEBUG: KDTree построен с {len(self.kdtree_data_map)} записями.")  # DEBUG

    def _find_magnetic_snap_target(self, context, mouse_pos_region, snap_distance_m):
        """Ищет ближайшую точку для привязки (вершину, ребро, грань) в других объектах.
        Приоритет: Вершина > Ребро > Грань.
        Возвращает (world_co, snap_type, bpy.types.Object) или (None, None, None).
        snap_type: 'VERT', 'EDGE', 'FACE', или None.
        """
        region = context.region
        rv3d = context.region_data

        if not region or not rv3d:
            print("DEBUG: Region или RV3D не найдены.")  # DEBUG
            return None, None, None

        view_vector = region_2d_to_vector_3d(region, rv3d, mouse_pos_region)
        ray_origin = region_2d_to_origin_3d(region, rv3d, mouse_pos_region)
        print(f"DEBUG: Мышь 2D: {mouse_pos_region}, Ray origin: {ray_origin}, Ray direction: {view_vector}")  # DEBUG

        best_snap_world_co = None
        best_snap_type = None
        best_snap_object = None
        min_dist_sq = snap_distance_m * snap_distance_m  # Squared distance for comparison

        depsgraph = context.evaluated_depsgraph_get()
        props = context.scene.magnetic_lasso_props

        print(f"DEBUG: Начинаем поиск привязки. Макс. дистанция (м): {snap_distance_m:.3f}")  # DEBUG

        # --- 1. Поиск ближайшей вершины (приоритет) ---
        if self.vertex_kdtree:
            # Сначала делаем ray_cast, чтобы получить 3D-точку под курсором,
            # относительно которой будем искать ближайшие вершины в KDTree.
            # Увеличиваем дистанцию ray_cast для лучшего попадания в большие/далёкие объекты
            ray_cast_distance_for_kdtree = snap_distance_m * 5  # Увеличено для надежности
            hit_rc, hit_loc_rc, _, _, hit_obj_rc, _ = context.scene.ray_cast(
                depsgraph, ray_origin, view_vector, distance=ray_cast_distance_for_kdtree
            )
            print(
                f"DEBUG: Raycast для поиска KDTree: попал={hit_rc}, объект={hit_obj_rc.name if hit_obj_rc else 'None'}")  # DEBUG

            # Если ray-cast не попал, используем точку пересечения с плоскостью Z=0
            if hit_rc:
                search_point = hit_loc_rc
            else:
                # Пересечение луча с плоскостью Z=0 (где находится Plane)
                if abs(view_vector.z) > 0.001:  # Избегаем деления на ноль
                    t = -ray_origin.z / view_vector.z
                    search_point = ray_origin + view_vector * t
                else:
                    search_point = ray_origin + view_vector * snap_distance_m  # Fallback
            print(f"DEBUG: Точка поиска в KDTree: {search_point}, дистанция: {snap_distance_m}")  # DEBUG

            # Ищем ближайшую вершину в KD-дереве
            kdtree_result = self.vertex_kdtree.find_range(search_point, snap_distance_m)
            print(f"DEBUG: KDTree найдено результатов: {len(kdtree_result)}")  # DEBUG
            
            if len(kdtree_result) == 0:
                # Попробуем с увеличенной дистанцией для отладки
                kdtree_result_large = self.vertex_kdtree.find_range(search_point, snap_distance_m * 10)
                print(f"DEBUG: KDTree с увеличенной дистанцией (x10): {len(kdtree_result_large)} результатов")  # DEBUG
                
                # Если есть результаты с увеличенной дистанцией, используем их
                if len(kdtree_result_large) > 0:
                    kdtree_result = kdtree_result_large
                    print(f"DEBUG: Используем результаты с увеличенной дистанцией")  # DEBUG

            closest_kdtree_vert_co = None
            closest_kdtree_vert_obj = None
            closest_kdtree_dist_sq = float('inf')

            for co, index, distance in kdtree_result:
                if index not in self.kdtree_data_map:  # Проверка на всякий случай
                    print(f"DEBUG: Индекс {index} не найден в kdtree_data_map. Пропуск.")  # DEBUG
                    continue
                obj_ref, vert_idx = self.kdtree_data_map[index]
                world_co = Vector(co)
                dist_sq = (world_co - search_point).length_squared
                if dist_sq < closest_kdtree_dist_sq:
                    closest_kdtree_dist_sq = dist_sq
                    closest_kdtree_vert_co = world_co
                    closest_kdtree_vert_obj = obj_ref

            if closest_kdtree_vert_co and closest_kdtree_dist_sq < min_dist_sq:
                best_snap_world_co = closest_kdtree_vert_co
                best_snap_type = 'VERT'
                best_snap_object = closest_kdtree_vert_obj
                min_dist_sq = closest_kdtree_dist_sq
                print(
                    f"DEBUG: Найдена привязка к ВЕРШИНЕ: {best_snap_object.name}, дистанция: {math.sqrt(min_dist_sq) * 1000:.1f}мм")  # DEBUG

        # --- 2. Поиск ближайшей точки на ребре или грани (если опции включены) ---
        # Если уже нашли вершину и привязка к рёбрам/граням отключена, то пропускаем дальнейшие проверки.
        if (best_snap_type == 'VERT' and not props.snap_to_edges and not props.snap_to_faces):
            print("DEBUG: Привязка к вершине найдена, рёбра/грани отключены. Пропуск.")  # DEBUG
            return best_snap_world_co, best_snap_type, best_snap_object

        # Выполняем ray_cast, чтобы получить точку на поверхности
        # Увеличиваем дистанцию ray_cast для надежности
        ray_cast_distance_for_surface = snap_distance_m * 5  # Увеличено для надежности
        hit, hit_location, hit_normal, hit_index, hit_object, hit_matrix = context.scene.ray_cast(
            depsgraph, ray_origin, view_vector, distance=ray_cast_distance_for_surface
        )
        print(
            f"DEBUG: Raycast для поверхности: попал={hit}, объект={hit_object.name if hit_object else 'None'}")  # DEBUG

        if hit and hit_object in self.other_snap_objects:
            evaluated_object_hit = hit_object.evaluated_get(depsgraph)

            bm_temp = bmesh.new()
            bm_temp.from_mesh(evaluated_object_hit.data)
            bm_temp.verts.ensure_lookup_table()
            bm_temp.edges.ensure_lookup_table()
            bm_temp.faces.ensure_lookup_table()

            # Check closest point on edge (if enabled and potentially closer)
            if props.snap_to_edges:
                for edge in bm_temp.edges:
                    v1_co_world = evaluated_object_hit.matrix_world @ edge.verts[0].co
                    v2_co_world = evaluated_object_hit.matrix_world @ edge.verts[1].co

                    closest_point_on_edge = _closest_point_on_line_segment(hit_location, v1_co_world, v2_co_world)
                    dist_sq = (closest_point_on_edge - hit_location).length_squared

                    if dist_sq < min_dist_sq:
                        min_dist_sq = dist_sq
                        best_snap_world_co = closest_point_on_edge
                        best_snap_type = 'EDGE'
                        best_snap_object = hit_object
                        print(
                            f"DEBUG: Найдена привязка к РЕБРУ: {best_snap_object.name}, дистанция: {math.sqrt(min_dist_sq) * 1000:.1f}мм")  # DEBUG

            # Check closest point on face (if enabled and potentially closer)
            if props.snap_to_faces and best_snap_type not in ['VERT', 'EDGE']:
                dist_to_hit_loc_sq = (hit_location - ray_origin).length_squared  # Расстояние от луча до точки попадания
                if dist_to_hit_loc_sq < min_dist_sq:
                    min_dist_sq = dist_to_hit_loc_sq
                    best_snap_world_co = hit_location
                    best_snap_type = 'FACE'
                    best_snap_object = hit_object
                    print(
                        f"DEBUG: Найдена привязка к ГРАНИ: {best_snap_object.name}, дистанция: {math.sqrt(min_dist_sq) * 1000:.1f}мм")  # DEBUG

            bm_temp.free()
        else:
            print("DEBUG: Raycast для поверхности не попал в целевой объект.")  # DEBUG

        print(f"DEBUG: Итоговая привязка: {best_snap_type}, Координаты: {best_snap_world_co}")  # DEBUG
        return best_snap_world_co, best_snap_type, best_snap_object

    def _check_min_distance_and_density(self, context, candidate_world_co, properties):
        """
        Проверяет, соблюдается ли минимальное расстояние и адаптивная плотность.
        """
        if not candidate_world_co:
            print("DEBUG: _check_min_distance_and_density: candidate_world_co is None.")  # DEBUG
            return False

        if self.bmesh.verts:
            self.bmesh.verts.ensure_lookup_table()
            last_vertex_co = self.bmesh.verts[-1].co
            dist_3d = (candidate_world_co - last_vertex_co).length

            min_vertex_distance_m = units_mm_to_m(properties.min_vertex_distance)
            if properties.adaptive_density and len(self.bmesh.verts) > 1:
                prev_vector = (last_vertex_co - self.bmesh.verts[-2].co).normalized()
                current_vector = (candidate_world_co - last_vertex_co).normalized()

                if prev_vector.length > 0 and current_vector.length > 0:
                    angle = prev_vector.angle(current_vector)
                    if angle > math.radians(properties.corner_angle_threshold):
                        min_vertex_distance_m *= 0.5

            result = dist_3d > min_vertex_distance_m
            print(
                f"DEBUG: _check_min_distance_and_density: dist={dist_3d * 1000:.1f}мм, min_dist={min_vertex_distance_m * 1000:.1f}мм, result={result}")  # DEBUG
            return result

        print("DEBUG: _check_min_distance_and_density: Первая точка, разрешено добавление.")  # DEBUG
        return True  # For the first point

    def _can_add_vertex(self, context, candidate_world_co, properties, current_snap_type):
        """
        Определяет, можно ли добавить новую вершину.
        В режиме 'Магнитный' - только если есть активная привязка.
        Во всех режимах - если соблюдается минимальное расстояние.
        """
        print(f"DEBUG: _can_add_vertex: Режим={properties.drawing_mode}, Тип привязки={current_snap_type}, candidate_world_co={candidate_world_co}")  # DEBUG
        
        # ВРЕМЕННО: добавляем режим отладки
        if hasattr(properties, 'debug_mode') and properties.debug_mode:
            print("DEBUG: _can_add_vertex: Режим отладки - принудительно разрешаем все точки")  # DEBUG
            # В режиме отладки всегда разрешаем добавление точек БЕЗ проверок
            return True
            
        # Если режим Магнитный, и нет активной привязки, то нельзя добавить вершину
        if properties.drawing_mode == 'MAGNETIC' and not current_snap_type:
            print("DEBUG: _can_add_vertex: Магнитный режим, нет привязки. Отклонено.")  # DEBUG
            return False

        # Далее проверяем минимальное расстояние и адаптивную плотность
        result = self._check_min_distance_and_density(context, candidate_world_co, properties)
        print(f"DEBUG: _can_add_vertex: Проверка мин. дистанции/плотности: {result}")  # DEBUG
        return result

    def freehand_point(self, context, event, origin, direction):
        """Режим свободной руки без привязки."""
        hit, location, _, _, _, _ = context.scene.ray_cast(
            context.view_layer.depsgraph, origin, direction
        )

        if hit:
            return location
        else:
            # Проекция на плоскость
            if self.bmesh and self.bmesh.verts:
                self.bmesh.verts.ensure_lookup_table()
                plane_co = self.bmesh.verts[-1].co
            else:
                plane_co = context.scene.cursor.location

            # Использование view_matrix для получения нормали
            plane_no = -context.region_data.view_matrix.inverted().col[2]
            intersect_loc = intersect_line_plane(
                origin,
                origin + direction * 1000,
                plane_co,
                plane_no
            )

            return intersect_loc if intersect_loc else origin + direction * 5

    def surface_point(self, context, event, origin, direction):
        """Проекция на поверхность."""
        hit, location, normal, _, obj, _ = context.scene.ray_cast(
            context.view_layer.depsgraph, origin, direction
        )

        if hit:
            # Немного смещаем точку по нормали для избежания z-fighting
            return location + normal * units_mm_to_m(0.1)

        return None

    def planar_point(self, context, event, origin, direction):
        """Рисование в плоскости."""
        # Определяем плоскость на основе вида
        rv3d = context.region_data
        # Использование view_matrix для получения нормали
        plane_no = -rv3d.view_matrix.inverted().col[2]

        if self.bmesh and self.bmesh.verts:
            self.bmesh.verts.ensure_lookup_table()
            plane_co = self.bmesh.verts[0].co  # Используем первую точку как базу
        else:
            plane_co = context.scene.cursor.location

        intersect_loc = intersect_line_plane(
            origin,
            origin + direction * 1000,
            plane_co,
            plane_no
        )

        return intersect_loc

    def edge_slide_point(self, context, event, origin, direction):
        """Скольжение по рёбрам."""
        # Находим ближайшее ребро
        min_dist = float('inf')
        best_point = None

        for obj in self.other_snap_objects:
            if obj.type != 'MESH':
                continue

            mw = obj.matrix_world
            # Получаем актуальные данные меша для объекта
            depsgraph = context.evaluated_depsgraph_get()
            eval_obj = obj.evaluated_get(depsgraph)
            if not eval_obj or not eval_obj.data:
                continue

            for edge in eval_obj.data.edges:
                v1 = mw @ eval_obj.data.vertices[edge.vertices[0]].co
                v2 = mw @ eval_obj.data.vertices[edge.vertices[1]].co

                # Находим ближайшую точку на ребре к лучу
                edge_vec = v2 - v1
                edge_len = edge_vec.length

                if edge_len == 0:
                    continue

                edge_dir = edge_vec / edge_len

                # Проекция луча на ребро
                ray_point = origin + direction * 5
                to_ray = ray_point - v1
                proj_len = to_ray.dot(edge_dir)

                if 0 <= proj_len <= edge_len:
                    point_on_edge = v1 + edge_dir * proj_len
                    dist = (point_on_edge - ray_point).length

                    if dist < min_dist:
                        min_dist = dist
                        best_point = point_on_edge

        return best_point if best_point else self.snap_candidate

    def add_vertex(self, coord):
        """Добавляет вершину с буферизацией."""
        if not coord:
            print("DEBUG: add_vertex: coord is None, skipping.")  # DEBUG
            return

        # Если это первая вершина, просто добавляем её
        if not self.bmesh.verts:
            new_vert = self.bmesh.verts.new(coord)
            self.point_count = 1
            self.flush_to_mesh()  # Однократное обновление для первой вершины
            self.history.push_state(self.bmesh.verts, self.bmesh.edges)
            if self.predictor:
                self.predictor.update(coord)
            self.bmesh.verts.ensure_lookup_table()  # Обновляем lookup_table после добавления
            print(f"DEBUG: add_vertex: Первая вершина добавлена в {coord}")  # DEBUG
            return

        # Если bmesh уже содержит вершины
        self.bmesh.verts.ensure_lookup_table()
        prev_vert = self.bmesh.verts[-1]

        new_vert = self.bmesh.verts.new(coord)
        self.bmesh.verts.ensure_lookup_table()  # Обновляем lookup_table после добавления

        # Проверяем, существует ли ребро между prev_vert и new_vert
        try:
            # Создаём ребро
            edge = self.bmesh.edges.new((prev_vert, new_vert))

            # Обновляем статистику
            edge_length = (new_vert.co - prev_vert.co).length
            self.path_length += edge_length
            print(
                f"DEBUG: add_vertex: Вершина добавлена в {coord}, ребро создано. Длина пути: {self.path_length * 1000:.1f}мм")  # DEBUG

        except ValueError as e:
            # Если ребро не удалось создать (например, уже существует или вершины идентичны)
            print(f"ОШИБКА: Не удалось создать ребро: {e}")
            print(f"Предыдущая вершина: {prev_vert.co}, Новая вершина: {new_vert.co}")
            print(f"Индекс пред. вершины: {prev_vert.index}, Индекс новой вершины: {new_vert.index}")

            # Удаляем только что добавленную вершину, если ребро не было создано
            self.bmesh.verts.remove(new_vert)
            self.bmesh.verts.ensure_lookup_table()
            self.bmesh.edges.ensure_lookup_table()
            return  # Прерываем добавление, если не удалось создать ребро

        self.point_count = len(self.bmesh.verts)

        self.bmesh.verts.ensure_lookup_table()
        self.bmesh.edges.ensure_lookup_table()

        # Сохраняем в историю
        self.history.push_state(self.bmesh.verts, self.bmesh.edges)

        # Обновляем предсказатель
        if self.predictor:
            self.predictor.update(coord)

        # Буферизированное обновление меша
        self.update_counter += 1
        if self.update_counter >= self.update_threshold:
            self.flush_to_mesh()
            self.update_counter = 0

    def flush_to_mesh(self):
        """Применяет изменения к мешу."""
        if self.bmesh and self.new_obj:
            try:
                self.bmesh.to_mesh(self.new_obj.data)
                self.new_obj.data.update()
                # print("DEBUG: flush_to_mesh: Меш обновлен.") # DEBUG
            except Exception as e:
                print(f"ОШИБКА: flush_to_mesh: {e}")  # DEBUG

    def delete_last_vertex(self):
        """Удаляет последнюю добавленную вершину."""
        if len(self.bmesh.verts) > 0:
            self.bmesh.verts.ensure_lookup_table()
            # Обновляем статистику
            if len(self.bmesh.verts) > 1:
                last_edge_length = (
                        self.bmesh.verts[-1].co -
                        self.bmesh.verts[-2].co
                ).length
                self.path_length -= last_edge_length

            last_vert = self.bmesh.verts[-1]
            self.bmesh.verts.remove(last_vert)

            self.point_count = len(self.bmesh.verts)

            self.bmesh.verts.ensure_lookup_table()
            self.bmesh.edges.ensure_lookup_table()

            self.flush_to_mesh()
            print("DEBUG: delete_last_vertex: Последняя вершина удалена.")  # DEBUG

    def undo(self):
        """Отменяет последнее действие."""
        state = self.history.undo()
        if state:
            self.restore_state(state)
            print("DEBUG: undo: Состояние отменено.")  # DEBUG

    def redo(self):
        """Повторяет отменённое действие."""
        state = self.history.redo()
        if state:
            self.restore_state(state)
            print("DEBUG: redo: Состояние повторено.")  # DEBUG

    def restore_state(self, state):
        """Восстанавливает состояние из истории."""
        self.bmesh.clear()

        for co in state['vertices']:
            self.bmesh.verts.new(co)

        self.bmesh.verts.ensure_lookup_table()
        for v1_idx, v2_idx in state['edges']:
            if v1_idx < len(self.bmesh.verts) and v2_idx < len(self.bmesh.verts) and v1_idx != v2_idx:
                try:
                    self.bmesh.edges.new((
                        self.bmesh.verts[v1_idx],
                        self.bmesh.verts[v2_idx]
                    ))
                except ValueError:
                    pass

        self.bmesh.edges.ensure_lookup_table()
        self.flush_to_mesh()

        self.point_count = len(self.bmesh.verts)
        self.recalculate_path_length()

    def recalculate_path_length(self):
        """Пересчитывает длину пути."""
        self.path_length = 0
        for edge in self.bmesh.edges:
            self.path_length += edge.calc_length()

    def close_loop(self):
        """Замыкает контур."""
        if len(self.bmesh.verts) > 2:
            self.bmesh.verts.ensure_lookup_table()
            first_vert = self.bmesh.verts[0]
            last_vert = self.bmesh.verts[-1]

            existing_edge = None
            for edge in self.bmesh.edges:
                if (first_vert in edge.verts and last_vert in edge.verts):
                    existing_edge = edge
                    break

            if not existing_edge:
                try:
                    self.bmesh.edges.new((first_vert, last_vert))
                    edge_length = (first_vert.co - last_vert.co).length
                    self.path_length += edge_length
                    print("DEBUG: close_loop: Контур замкнут.")  # DEBUG
                except ValueError:
                    print("Предупреждение: Не удалось замкнуть контур (возможно, ребро уже существует).")

            self.flush_to_mesh()

    def apply_post_processing(self, context):
        """Применяет пост-обработку к пути."""
        props = context.scene.magnetic_lasso_props

        if not self.bmesh or len(self.bmesh.verts) < 2:
            return

        points = [v.co.copy() for v in self.bmesh.verts]

        if props.auto_smooth:
            points = PathPostProcessor.smooth_path(
                points,
                props.smooth_iterations,
                props.smooth_factor
            )

        if props.auto_simplify:
            points = PathPostProcessor.simplify_path(
                points,
                units_mm_to_m(props.simplify_tolerance)
            )

        self.bmesh.clear()

        for point in points:
            self.bmesh.verts.new(point)

        self.bmesh.verts.ensure_lookup_table()

        for i in range(len(points) - 1):
            try:
                self.bmesh.edges.new((self.bmesh.verts[i], self.bmesh.verts[i + 1]))
            except ValueError:
                pass

        if props.close_loop_on_finish and len(self.bmesh.verts) > 2:
            try:
                self.bmesh.edges.new((self.bmesh.verts[0], self.bmesh.verts[-1]))
            except ValueError:
                pass

        self.bmesh.edges.ensure_lookup_table()
        self.flush_to_mesh()
        print("DEBUG: apply_post_processing: Пост-обработка применена.")  # DEBUG

    def apply_modifiers(self, context):
        """Применяет модификаторы к объекту."""
        props = context.scene.magnetic_lasso_props

        if props.auto_solidify:
            solidify = self.new_obj.modifiers.new("Твердотельность", 'SOLIDIFY')
            solidify.thickness = units_mm_to_m(props.solidify_thickness)
            solidify.offset = 0
            print("DEBUG: apply_modifiers: Модификатор Solidify добавлен.")  # DEBUG

    def modal(self, context, event):
        """Основной модальный цикл."""
        if not self.is_running:
            return {'PASS_THROUGH'}

        try:
            context.area.tag_redraw()
            props = context.scene.magnetic_lasso_props

            current_time = time.time()
            self.last_update_time = current_time

            # Обновляем список других объектов, если пользователь добавляет/удаляет их (реже)
            if int(current_time * 0.5) % 2 == 0:  # Каждые 4 секунды вместо 1
                new_objects = _get_other_mesh_objects(context, self.new_obj)
                if len(new_objects) != len(self.other_snap_objects):
                    self.other_snap_objects = new_objects
                    self._build_vertex_kdtree(context)
                    print(f"DEBUG: KDTree обновлен из-за изменения объектов")  # DEBUG

            if event.type == 'MOUSEMOVE':
                mouse_pos_region = Vector((event.mouse_region_x, event.mouse_region_y))

                origin_ray, direction_ray = get_view_ray(context, event)

                # Всегда обновляем cursor_3d_loc для отрисовки радиуса привязки
                hit_for_cursor, hit_loc_for_cursor, _, _, _, _ = context.scene.ray_cast(
                    context.view_layer.depsgraph, origin_ray, direction_ray
                )
                self.cursor_3d_loc = hit_loc_for_cursor if hit_for_cursor else origin_ray + direction_ray * 5

                if props.drawing_mode == 'MAGNETIC':
                    print(f"DEBUG: Магнитный режим, объектов для привязки: {len(self.other_snap_objects)}")  # DEBUG
                    snap_world_co, snap_type, snap_obj = self._find_magnetic_snap_target(
                        context, mouse_pos_region, units_mm_to_m(props.max_snap_distance)
                    )
                    print(f"DEBUG: Результат поиска привязки: co={snap_world_co}, type={snap_type}")  # DEBUG

                    self.snap_target_type = snap_type
                    self.snap_target_obj_ref = snap_obj

                    if snap_world_co:
                        self.snap_candidate = snap_world_co

                        if props.use_angle_snap and self.bmesh and self.bmesh.verts:
                            self.snap_candidate = self._apply_angle_snap(
                                [(snap_world_co, 0, 0)], context
                            )
                            if self.snap_candidate:
                                self.snap_candidate = Vector(self.snap_candidate)
                            else:
                                self.snap_candidate = snap_world_co

                        # Логика добавления точки ТОЛЬКО ПРИ АКТИВНОЙ ПРИВЯЗКЕ
                        if self._can_add_vertex(context, self.snap_candidate, props, self.snap_target_type):
                            self.add_vertex(self.snap_candidate)
                    else:
                        if self.bmesh and self.bmesh.verts:
                            self.bmesh.verts.ensure_lookup_table()
                            plane_co = self.bmesh.verts[-1].co
                        else:
                            plane_co = context.scene.cursor.location

                        plane_no = -context.region_data.view_matrix.inverted().col[2]

                        intersect_loc = intersect_line_plane(
                            origin_ray,
                            origin_ray + direction_ray * 1000,
                            plane_co,
                            plane_no
                        )
                        self.snap_candidate = intersect_loc if intersect_loc else origin_ray + direction_ray * 5
                        self.snap_target_type = None

                elif props.drawing_mode == 'FREEHAND':
                    self.snap_candidate = self.freehand_point(context, event, origin_ray, direction_ray)
                    self.snap_target_type = None
                    print(f"DEBUG: FREEHAND режим, кандидат: {self.snap_candidate}")  # DEBUG
                    if self._can_add_vertex(context, self.snap_candidate, props, self.snap_target_type):
                        self.add_vertex(self.snap_candidate)
                        print(f"DEBUG: FREEHAND точка добавлена!")  # DEBUG

                elif props.drawing_mode == 'SURFACE':
                    self.snap_candidate = self.surface_point(context, event, origin_ray, direction_ray)
                    self.snap_target_type = None
                    if self._can_add_vertex(context, self.snap_candidate, props, self.snap_target_type):
                        self.add_vertex(self.snap_candidate)

                elif props.drawing_mode == 'PLANAR':
                    self.snap_candidate = self.planar_point(context, event, origin_ray, direction_ray)
                    self.snap_target_type = None
                    if self._can_add_vertex(context, self.snap_candidate, props, self.snap_target_type):
                        self.add_vertex(self.snap_candidate)

                elif props.drawing_mode == 'EDGE_SLIDE':
                    self.snap_candidate = self.edge_slide_point(context, event, origin_ray, direction_ray)
                    self.snap_target_type = None
                    if self._can_add_vertex(context, self.snap_candidate, props, self.snap_target_type):
                        self.add_vertex(self.snap_candidate)

                # Обновляем предсказание
                if props.use_prediction and self.predictor:
                    self.predicted_point = self.predictor.predict_next()

            # Горячие клавиши
            elif event.type == 'TAB' and event.value == 'PRESS':
                modes = ['MAGNETIC', 'FREEHAND', 'SURFACE', 'PLANAR', 'EDGE_SLIDE']
                current_idx = modes.index(props.drawing_mode)
                props.drawing_mode = modes[(current_idx + 1) % len(modes)]
                self.report({'INFO'}, f"Режим: {props.drawing_mode}")

            elif event.type == 'C' and event.value == 'PRESS':
                self.close_loop()
                return self.finish(context)

            elif event.type == 'S' and event.value == 'PRESS':
                props.auto_smooth = not props.auto_smooth
                self.report({'INFO'}, f"Сглаживание: {'Вкл' if props.auto_smooth else 'Выкл'}")

            elif event.type == 'Z' and event.value == 'PRESS' and event.ctrl:
                self.undo()

            elif event.type == 'Y' and event.value == 'PRESS' and event.ctrl:
                self.redo()

            elif event.type == 'BACK_SPACE' and event.value == 'PRESS':
                self.delete_last_vertex()

            elif event.type in {'LEFTMOUSE', 'RET'}:
                self.apply_post_processing(context)

                if props.close_loop_on_finish:
                    self.close_loop()

                self.apply_modifiers(context)

                return self.finish(context)

            elif event.type in {'RIGHTMOUSE', 'ESC'}:
                return self.cancel(context)

            return {'RUNNING_MODAL'}

        except Exception as e:
            self.report({'ERROR'}, f"Ошибка: {str(e)}")
            traceback.print_exc()
            return self.cancel(context)

    def invoke(self, context, event):
        """Инициализация оператора."""
        self.bmesh = None
        self.new_obj = None
        self.snap_candidate = None
        self.cursor_3d_loc = None
        self.draw_handlers = []
        self.is_running = False

        self.snap_target_type = None
        self.snap_target_obj_ref = None
        self.other_snap_objects = []
        self.vertex_kdtree = None
        self.kdtree_data_map = {}

        self.update_counter = 0
        self.update_threshold = 3

        self.history = PathHistory()

        self.predictor = SmartSnapPredictor()
        self.predicted_point = None

        self.path_length = 0.0
        self.point_count = 0

        self.hover_time = 0
        self.last_update_time = time.time()

        try:
            mesh = bpy.data.meshes.new(name="MagneticLassoPath")
            self.new_obj = bpy.data.objects.new(name="Путь_МагнитноеЛассо", object_data=mesh)
            context.collection.objects.link(self.new_obj)
            context.view_layer.objects.active = self.new_obj
            self.new_obj.select_set(True)

            self.bmesh = bmesh.new()

            self.other_snap_objects = _get_other_mesh_objects(context, self.new_obj)
            print(f"DEBUG: Объектов для привязки найдено при старте: {len(self.other_snap_objects)}")  # DEBUG
            self._build_vertex_kdtree(context)

            if not self.other_snap_objects and context.scene.magnetic_lasso_props.drawing_mode == 'MAGNETIC':
                self.report({'WARNING'},
                            "Нет других меш-объектов для привязки. Аддон будет работать в режиме 'Свободная рука'.")
                context.scene.magnetic_lasso_props.drawing_mode = 'FREEHAND'
            elif not self.other_snap_objects:
                self.report({'INFO'},
                            "Нет других меш-объектов для привязки. Режимы 'Магнитный' и 'По рёбрам' не будут работать.")

            self.is_running = True

            self.draw_handlers.append(
                bpy.types.SpaceView3D.draw_handler_add(
                    self.draw_callback_3d, (context,), 'WINDOW', 'POST_VIEW'
                )
            )
            self.draw_handlers.append(
                bpy.types.SpaceView3D.draw_handler_add(
                    self.draw_callback_2d, (context,), 'WINDOW', 'POST_PIXEL'
                )
            )

            context.window_manager.modal_handler_add(self)
            context.workspace.status_text_set(
                "Магнитное Лассо Pro: ЛКМ/Enter - Завершить | ПКМ/Esc - Отмена | C - Замкнуть | Tab - Режим | Ctrl+Z - Отмена"
            )
            print("DEBUG: Оператор запущен.")  # DEBUG
            return {'RUNNING_MODAL'}

        except Exception as e:
            self.report({'ERROR'}, f"Ошибка инициализации: {str(e)}")
            traceback.print_exc()  # Выводим полный трейсбек для отладки
            return {'CANCELLED'}

    def _apply_angle_snap(self, found_points_tuple_list, context):
        """Применяет угловую привязку к ближайшей точке."""
        props = context.scene.magnetic_lasso_props

        if not self.bmesh.verts or not found_points_tuple_list:
            return None

        self.bmesh.verts.ensure_lookup_table()
        last_point = self.bmesh.verts[-1].co
        angle_increment = math.radians(props.angle_snap_increment)

        co, _, _ = found_points_tuple_list[0]
        point = Vector(co)
        vec = point - last_point

        if vec.length == 0:
            return point

        angle = math.atan2(vec.y, vec.x)
        snapped_angle = round(angle / angle_increment) * angle_increment

        dist = vec.length

        snapped_vec_xy = Vector((math.cos(snapped_angle) * dist, math.sin(snapped_angle) * dist, 0))

        return last_point + snapped_vec_xy + Vector((0, 0, vec.z))

    def finish(self, context):
        """Завершение работы оператора."""
        self.flush_to_mesh()

        if self.bmesh:
            self.bmesh.free()

        self.cleanup(context)
        context.workspace.status_text_set("")

        self.report({'INFO'},
                    f"Путь создан: {self.point_count} точек, "
                    f"длина {units_m_to_mm(self.path_length):.1f} мм")
        print("DEBUG: Оператор завершен.")  # DEBUG
        return {'FINISHED'}

    def cancel(self, context):
        """Отмена работы оператора."""
        if self.bmesh:
            self.bmesh.free()

        if self.new_obj:
            bpy.data.objects.remove(self.new_obj, do_unlink=True)

        self.cleanup(context)
        context.workspace.status_text_set("")
        self.report({'INFO'}, "Операция 'Магнитное Лассо Pro' отменена.")
        print("DEBUG: Оператор отменен.")  # DEBUG
        return {'CANCELLED'}

    def cleanup(self, context):
        """Очистка ресурсов."""
        if self.history:
            self.history.clear()

        for handler in self.draw_handlers:
            try:
                bpy.types.SpaceView3D.draw_handler_remove(handler, 'WINDOW')
            except Exception as e:
                print(f"DEBUG: Ошибка при удалении обработчика отрисовки: {e}")  # DEBUG
        self.draw_handlers.clear()

        self.is_running = False

        self.snap_target_type = None
        self.snap_target_obj_ref = None
        self.other_snap_objects = []
        self.vertex_kdtree = None
        self.kdtree_data_map = {}
        self.bmesh = None
        self.new_obj = None
        print("DEBUG: Ресурсы очищены.")  # DEBUG

    # --- Функции отрисовки ---

    def draw_callback_3d(self, context):
        """Отрисовка в 3D пространстве."""
        props = context.scene.magnetic_lasso_props

        if not self.is_running or not props.draw_visuals:
            return

        gpu.state.blend_set('ALPHA')
        gpu.state.line_width_set(2.0)

        shader = gpu.shader.from_builtin('UNIFORM_COLOR')

        # Линия до кандидата с градиентом
        if self.bmesh and self.bmesh.verts and self.snap_candidate:
            self.bmesh.verts.ensure_lookup_table()
            self.draw_gradient_line(shader,
                                    self.bmesh.verts[-1].co,
                                    self.snap_candidate)

        # Точка-кандидат с анимацией (если есть активная привязка)
        if props.drawing_mode == 'MAGNETIC' and self.snap_candidate and self.snap_target_type:
            self.draw_animated_snap_point(shader, self.snap_candidate, self.snap_target_type)
        elif self.snap_candidate and props.drawing_mode != 'MAGNETIC':
            # Отрисовываем обычный курсор для других режимов
            self.draw_simple_cursor_point(shader, self.snap_candidate)

        # Предсказанная точка
        if props.use_prediction and self.predicted_point:
            self.draw_predicted_point(shader, self.predicted_point)

        # Радиус привязки
        if props.show_snap_radius and self.cursor_3d_loc and props.drawing_mode == 'MAGNETIC':
            self.draw_snap_radius(context, shader, self.cursor_3d_loc,
                                  units_mm_to_m(props.max_snap_distance))

        # Угловые направляющие
        if props.show_angle_guides and self.bmesh and self.bmesh.verts:
            self.bmesh.verts.ensure_lookup_table()
            self.draw_angle_guides(shader, self.bmesh.verts[-1].co)

        gpu.state.blend_set('NONE')
        gpu.state.line_width_set(1.0)

    def draw_gradient_line(self, shader, start, end):
        """Рисует линию с градиентом."""
        segments = 10
        for i in range(segments):
            t1 = i / segments
            t2 = (i + 1) / segments

            p1 = start.lerp(end, t1)
            p2 = start.lerp(end, t2)

            alpha = 1.0 - (t1 * 0.5)

            shader.bind()
            shader.uniform_float("color", (0.8, 0.1, 0.1, alpha))

            batch = batch_for_shader(shader, 'LINES', {"pos": [p1, p2]})
            batch.draw(shader)

    def draw_animated_snap_point(self, shader, point, snap_type):
        """Рисует анимированную точку привязки в зависимости от типа привязки."""
        pulse = abs(math.sin(time.time() * 5)) * 0.5 + 0.5
        size = 8 + pulse * 8

        shader.bind()

        if snap_type == 'VERT':
            shader.uniform_float("color", (0.1, 0.8, 0.1, pulse))  # Green for vertex
            gpu.state.point_size_set(size)
            batch = batch_for_shader(shader, 'POINTS', {"pos": [point]})
            batch.draw(shader)
        elif snap_type == 'EDGE':
            shader.uniform_float("color", (0.8, 0.1, 0.8, pulse))  # Magenta for edge
            gpu.state.point_size_set(size)
            batch = batch_for_shader(shader, 'POINTS', {"pos": [point]})
            batch.draw(shader)
        elif snap_type == 'FACE':
            shader.uniform_float("color", (0.1, 0.8, 0.8, pulse))  # Cyan for face
            gpu.state.point_size_set(size)
            batch = batch_for_shader(shader, 'POINTS', {"pos": [point]})
            batch.draw(shader)
        else:  # Fallback or no specific snap type (e.g., just hit_location)
            shader.uniform_float("color", (0.8, 0.8, 0.1, pulse))  # Yellowish
            gpu.state.point_size_set(size)
            batch = batch_for_shader(shader, 'POINTS', {"pos": [point]})
            batch.draw(shader)

    def draw_simple_cursor_point(self, shader, point):
        """Рисует простую точку для курсора в других режимах."""
        shader.bind()
        shader.uniform_float("color", (0.8, 0.8, 0.1, 0.7))  # Желтоватый для курсора

        gpu.state.point_size_set(6)
        batch = batch_for_shader(shader, 'POINTS', {"pos": [point]})
        batch.draw(shader)

    def draw_predicted_point(self, shader, point):
        """Рисует предсказанную точку."""
        shader.bind()
        shader.uniform_float("color", (0.5, 0.5, 1.0, 0.5))

        gpu.state.point_size_set(6)
        batch = batch_for_shader(shader, 'POINTS', {"pos": [point]})
        batch.draw(shader)

    def draw_snap_radius(self, context, shader, center, radius):
        """Рисует сферу радиуса привязки."""
        # Создаём круг из сегментов
        segments = 32
        points = []

        for i in range(segments + 1):
            angle = (i / segments) * math.pi * 2
            x = center.x + radius * math.cos(angle)
            y = center.y + radius * math.sin(angle)
            points.append(Vector((x, y, center.z)))

        shader.bind()
        shader.uniform_float("color", (0.5, 0.5, 0.5, 0.3))

        # Рисуем линии между точками
        for i in range(segments):
            batch = batch_for_shader(shader, 'LINES',
                                     {"pos": [points[i], points[i + 1]]})
            batch.draw(shader)

    def draw_angle_guides(self, shader, origin):
        """Рисует угловые направляющие."""
        props = bpy.context.scene.magnetic_lasso_props
        angle_increment = math.radians(props.angle_snap_increment)
        guide_length = units_mm_to_m(props.max_snap_distance) * 2

        num_guides = int(360 / props.angle_snap_increment)

        for i in range(num_guides):
            angle = (i / num_guides) * math.pi * 2
            direction = Vector((math.cos(angle), math.sin(angle), 0))
            end_point = origin + direction * guide_length

            shader.bind()
            shader.uniform_float("color", (0.3, 0.3, 0.3, 0.2))

            # Рисуем пунктирную линию
            segments = 10
            for j in range(0, segments, 2):
                t1 = j / segments
                t2 = min((j + 1) / segments, 1.0)
                p1 = origin.lerp(end_point, t1)
                p2 = origin.lerp(end_point, t2)

                batch = batch_for_shader(shader, 'LINES', {"pos": [p1, p2]})
                batch.draw(shader)

    def draw_callback_2d(self, context):
        """Отрисовка HUD в 2D."""
        if not self.is_running:
            return

        props = context.scene.magnetic_lasso_props

        # Основной HUD
        self.draw_main_hud(context)

        # Мини-карта
        if props.show_minimap and self.bmesh and len(self.bmesh.verts) > 1:
            self.draw_minimap(context)

        # Отрисовка цели привязки (оранжевый круг)
        if (props.drawing_mode == 'MAGNETIC' and self.snap_candidate and self.snap_target_type and
                hasattr(context, 'region') and context.region and
                hasattr(context, 'region_data') and context.region_data):

            region = context.region
            rv3d = context.region_data

            # Используем snap_candidate, который является мировой координатой привязки
            screen_co = location_3d_to_region_2d(region, rv3d, self.snap_candidate)

            if screen_co:
                self.draw_snap_target_circle(screen_co)

    def draw_snap_target_circle(self, screen_co):
        """Рисует кружок вокруг цели привязки на 2D."""
        shader_2d = gpu.shader.from_builtin('UNIFORM_COLOR')  # Получаем 2D шейдер

        circle_coords = []
        radius = 12
        segments = 16

        for i in range(segments + 1):
            angle = 2 * math.pi * i / segments
            x = screen_co[0] + radius * math.cos(angle)
            y = screen_co[1] + radius * math.sin(angle)
            circle_coords.append((float(x), float(y)))

        if len(circle_coords) > 1:
            batch = batch_for_shader(shader_2d, 'LINE_STRIP', {"pos": circle_coords})
            shader_2d.bind()
            shader_2d.uniform_float("color", (1.0, 0.4, 0.0, 1.0))  # Оранжевый цвет
            gpu.state.line_width_set(4.0)
            batch.draw(shader_2d)

            # Рисуем внутренний кружок для лучшей видимости
            inner_circle_coords = []
            inner_radius = 6
            for i in range(segments + 1):
                angle = 2 * math.pi * i / segments
                x = screen_co[0] + inner_radius * math.cos(angle)
                y = screen_co[1] + inner_radius * math.sin(angle)
                inner_circle_coords.append((float(x), float(y)))

            if len(inner_circle_coords) > 1:
                batch = batch_for_shader(shader_2d, 'LINE_STRIP', {"pos": inner_circle_coords})
                shader_2d.bind()
                shader_2d.uniform_float("color", (1.0, 0.8, 0.0, 0.8))  # Светло-оранжевый
                gpu.state.line_width_set(2.0)
                batch.draw(shader_2d)

        # Восстанавливаем GPU состояние
        gpu.state.blend_set('NONE')
        gpu.state.line_width_set(1.0)

    def draw_main_hud(self, context):
        """Рисует основной HUD."""
        font_id = 0
        props = context.scene.magnetic_lasso_props

        # Фон для HUD
        self.draw_hud_background(15, 30, 300, 180)

        # Заголовок
        blf.position(font_id, 25, 190, 0)
        blf.size(font_id, 16)

        status_color = (0.2, 1.0, 0.2, 1.0) if self.snap_candidate and props.drawing_mode == 'MAGNETIC' else (1.0, 0.8,
                                                                                                              0.2, 1.0)
        blf.color(font_id, *status_color)
        blf.draw(font_id, f"⚡ Магнитное Лассо Pro - {props.drawing_mode}")

        # Статистика
        y_pos = 165
        blf.size(font_id, 12)
        blf.color(font_id, 0.9, 0.9, 0.9, 1.0)

        stats = [
            f"Точек: {self.point_count}",
            f"Длина: {units_m_to_mm(self.path_length):.1f} мм",
            f"Режим: {props.drawing_mode}",
            f"Привязка: {'Активна' if self.snap_target_type else 'Нет'}",
        ]

        if props.use_prediction and self.predicted_point:
            stats.append("Предсказание: Активно")

        for stat in stats:
            blf.position(font_id, 25, y_pos, 0)
            blf.draw(font_id, stat)
            y_pos -= 18

        # Горячие клавиши
        y_pos = 60
        blf.size(font_id, 10)
        blf.color(font_id, 0.7, 0.7, 0.7, 1.0)

        hotkeys = [
            "Tab - Сменить режим | C - Замкнуть контур",
            "S - Вкл/Выкл сглаживание | Ctrl+Z/Y - Отмена/Повтор",
            "Backspace - Удалить точку | ЛКМ - Завершить",
        ]

        for key in hotkeys:
            blf.position(font_id, 25, y_pos, 0)
            blf.draw(font_id, key)
            y_pos -= 15

    def draw_hud_background(self, x, y, width, height):
        """Рисует полупрозрачный фон для HUD."""
        vertices = [
            (x, y), (x + width, y),
            (x + width, y + height), (x, y + height)
        ]

        indices = [(0, 1, 2), (2, 3, 0)]

        shader = gpu.shader.from_builtin('UNIFORM_COLOR')
        shader.bind()
        shader.uniform_float("color", (0.0, 0.0, 0.0, 0.7))

        batch = batch_for_shader(shader, 'TRIS',
                                 {"pos": vertices},
                                 indices=indices)
        batch.draw(shader)

    def draw_minimap(self, context):
        """Рисует мини-карту пути."""
        if not self.bmesh or len(self.bmesh.verts) < 2:
            return

        # Позиция и размер мини-карты
        map_x = context.region.width - 120
        map_y = context.region.height - 120
        map_size = 100

        # Фон мини-карты
        self.draw_hud_background(map_x, map_y, map_size, map_size)

        # Находим границы пути
        self.bmesh.verts.ensure_lookup_table()
        min_co = Vector(self.bmesh.verts[0].co)
        max_co = Vector(self.bmesh.verts[0].co)

        for vert in self.bmesh.verts:
            min_co.x = min(min_co.x, vert.co.x)
            min_co.y = min(min_co.y, vert.co.y)
            max_co.x = max(max_co.x, vert.co.x)
            max_co.y = max(max_co.y, vert.co.y)

        # Масштабируем путь для мини-карты
        scale = (map_size - 20) / max(max_co.x - min_co.x, max_co.y - min_co.y, 0.001)

        # Рисуем путь на мини-карте
        shader = gpu.shader.from_builtin('UNIFORM_COLOR')

        for edge in self.bmesh.edges:
            v1 = edge.verts[0].co
            v2 = edge.verts[1].co

            p1 = (
                map_x + 10 + (v1.x - min_co.x) * scale,
                map_y + 10 + (v1.y - min_co.y) * scale
            )
            p2 = (
                map_x + 10 + (v2.x - min_co.x) * scale,
                map_y + 10 + (v2.y - min_co.y) * scale
            )

            shader.bind()
            shader.uniform_float("color", (0.2, 0.8, 0.2, 1.0))

            batch = batch_for_shader(shader, 'LINES', {"pos": [p1, p2]})
            batch.draw(shader)


# --- Операторы для пресетов ---

class MAGNETIC_LASSO_OT_preset_save(bpy.types.Operator):
    """Сохранить текущие настройки как пресет."""
    bl_idname = "magnetic_lasso.preset_save"
    bl_label = "Сохранить пресет"

    preset_name: StringProperty(
        name="Имя пресета",
        default="Мой пресет"
    )

    def invoke(self, context, event):
        return context.window_manager.invoke_props_dialog(self)

    def execute(self, context):
        props = context.scene.magnetic_lasso_props
        PresetManager.save_preset(self.preset_name, props)
        props.current_preset = self.preset_name
        self.report({'INFO'}, f"Пресет '{self.preset_name}' сохранён")
        return {'FINISHED'}


class MAGNETIC_LASSO_OT_preset_menu(bpy.types.Operator):
    """Выбрать пресет из списка."""
    bl_idname = "magnetic_lasso.preset_menu"
    bl_label = "Выбрать пресет"

    def execute(self, context):
        bpy.context.window_manager.popup_menu(self.draw_preset_menu)
        return {'FINISHED'}

    def draw_preset_menu(self, menu, context):
        """Рисует меню пресетов."""
        presets = PresetManager.list_presets()
        if not presets:
            menu.layout.label(text="Нет сохранённых пресетов", icon='INFO')
            return

        for preset_name in presets:
            op = menu.layout.operator("magnetic_lasso.preset_load", text=preset_name)
            op.preset_name = preset_name


class MAGNETIC_LASSO_OT_preset_load(bpy.types.Operator):
    """Загрузить выбранный пресет."""
    bl_idname = "magnetic_lasso.preset_load"
    bl_label = "Загрузить пресет"

    preset_name: StringProperty()

    def execute(self, context):
        props = context.scene.magnetic_lasso_props
        if PresetManager.load_preset(self.preset_name, props):
            props.current_preset = self.preset_name
            self.report({'INFO'}, f"Пресет '{self.preset_name}' загружен.")
            return {'FINISHED'}
        else:
            self.report({'ERROR'}, f"Не удалось загрузить пресет '{self.preset_name}'.")
            return {'CANCELLED'}


# --- Регистрация ---

def menu_func(self, context):
    """Добавляет пункт в меню Mesh."""
    self.layout.operator(OBJECT_OT_magnetic_lasso_pro.bl_idname,
                         text="Магнитное Лассо Pro",
                         icon='CURVE_PATH')


def menu_func_main(self, context):
    """Добавляет пункт в основное меню Add."""
    self.layout.separator()
    self.layout.operator(OBJECT_OT_magnetic_lasso_pro.bl_idname,
                         text="Магнитное Лассо Pro",
                         icon='CURVE_PATH')


classes = (
    MagneticLassoProperties,
    VIEW3D_PT_magnetic_lasso_panel,
    OBJECT_OT_magnetic_lasso_pro,
    MAGNETIC_LASSO_OT_preset_save,
    MAGNETIC_LASSO_OT_preset_menu,
    MAGNETIC_LASSO_OT_preset_load,
)


def register():
    if bpy.app.version < (3, 0, 0):
        print("Предупреждение: Магнитное Лассо Pro разработано для Blender 3.0+")

    for cls in classes:
        bpy.utils.register_class(cls)

    bpy.types.Scene.magnetic_lasso_props = PointerProperty(type=MagneticLassoProperties)

    try:
        if hasattr(bpy.types, 'VIEW3D_MT_mesh_add'):
            bpy.types.VIEW3D_MT_mesh_add.append(menu_func)
            print("✓ Добавлено в меню 'Сетка'")
    except Exception as e:
        print(f"Не удалось добавить в меню 'Сетка': {e}")

    try:
        if hasattr(bpy.types, 'VIEW3D_MT_add'):
            bpy.types.VIEW3D_MT_add.append(menu_func_main)
            print("✓ Добавлено в основное меню 'Добавить'")
    except Exception as e:
        print(f"Не удалось добавить в основное меню 'Добавить': {e}")

    print("\n" + "=" * 50)
    print("✅ Магнитное Лассо Pro успешно установлено!")
    print("=" * 50)
    print("Способы запуска:")
    print("1. Панель: N → Инструмент → Магнитное Лассо Pro")
    print("   (Большая кнопка '▶ ЗАПУСТИТЬ МАГНИТНОЕ ЛАССO')")
    print("2. Поиск: F3 → 'Магнитное Лассо'")
    print("3. Меню: Shift+A → Магнитное Лассо Pro")
    print("4. Меню: Shift+A → Сетка → Магнитное Лассо Pro")
    print("=" * 50 + "\n")


def unregister():
    try:
        bpy.types.VIEW3D_MT_mesh_add.remove(menu_func)
    except:
        pass

    try:
        bpy.types.VIEW3D_MT_add.remove(menu_func_main)
    except:
        pass

    if hasattr(bpy.types.Scene, 'magnetic_lasso_props'):
        del bpy.types.Scene.magnetic_lasso_props

    for cls in reversed(classes):
        try:
            bpy.utils.unregister_class(cls)
        except:
            pass
    print("❌ Магнитное Лассо Pro успешно удалено!")


if __name__ == "__main__":
    try:
        unregister()
    except:
        pass

    register()

    if hasattr(bpy.types.Scene, 'magnetic_lasso_props'):
        print("✅ Аддон готов к использованию!")
    else:
        print("⚠️ Проблема при регистрации аддона")

