import warnings
warnings.filterwarnings("ignore", category=UserWarning)
from ultralytics import YOLO

import cv2
import face_recognition
import numpy as np
import pickle
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

class VisionApp:
    def __init__(self):
        # уменьшаю качество видеопотока, чтобы не перегружать ноут infinix и поднять скорость
        self.video_capture = cv2.VideoCapture(0)
        self.video_capture.set(cv2.CAP_PROP_FRAME_WIDTH, 480)
        self.video_capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self.video_capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    def frame_read(self):
        # выдергиваем живой кадр для главного цикла в оркестраторе
        success, frame = self.video_capture.read()
        if success:
            cv2.imshow("Камера", frame)
        if not success:
            print("Нет доступа к камере")
        return frame 
                
class DataBaseLoader:
    def __init__(self):
        self.pickle_file = r"C:\Users\263\OneDrive\Desktop\vision\name.pickle"

    def pickle_file_read(self):
        # чтение бинарного файла со словарем эмбеддингов лиц родителей
        # читаем файл строго один раз при запуске программы, чтобы не грузить ssd
        with open(self.pickle_file, "rb") as file_name:
            loaded_data = pickle.load(file_name)
            return loaded_data

class SearchHuman:
    def __init__(self):
        self.model = YOLO(r'C:\Users\263\OneDrive\Desktop\vision\vision2.0\yolov8n.pt')
        # сделал кадровый шаг 30 (кулдаун), чтобы разгрузить процессор от лишней работы
        self.frame_count = 0
        self.FRAME_STEP = 30
        self.search_human = None

    def human_search(self, frame):
        # опрашиваем yolo строго раз в секунду (на 30 кадр), в остальное время гоним старый кэш
        if self.search_human is None or self.frame_count % self.FRAME_STEP == 0:
            self.search_human = self.model(frame, classes=[0], conf=0.5, verbose=False)
        
        self.frame_count += 1
        
        # защита от краша indexerror: проверяем, если yolo вообще нашла хоть одного человека
        if len(self.search_human[0].boxes) > 0:
            xyxy = self.search_human[0].boxes.xyxy.cpu().numpy()
            self.person_boxes = xyxy
        else:
            self.person_boxes = np.array([])
            
        return self.person_boxes

class FaceSearch:
    def __init__(self):
        pass
        
    def face_definition(self, bgr_frame):
        # ищем координаты лица в кадре через модель hog, чтобы не лагало на процессоре
        self.face_search = face_recognition.face_locations(bgr_frame, model='hog')
        self.face_detection = face_recognition.face_encodings(bgr_frame, known_face_locations=self.face_search)
        return self.face_detection

class FaceSave:
    def __init__(self, pickle_file):
        self.pickle_file = pickle_file
        
    def face_mine(self, face_detection):
        # если на живой матрице реально обнаружено лицо, запускаем проверку
        if len(face_detection) > 0:
            current_passport = face_detection[0]
            
            # прошиваем двухэтажную хэш-таблицу из бинарника для сравнения векторов
            for unique_name, frames_dict in self.pickle_file.items():
                for frame_key, reference_vector in frames_dict.items():
                    distances = face_recognition.face_distance(reference_vector, current_passport)
                    
                    # сравниваем полученное число с порогом 0.6
                    if distances <= 0.6:
                        print(f"в кадре {unique_name}")
                        return unique_name
            return "UNKNOWN PERSON"
        return "No face detected" 

class VideoTransmitter(BaseHTTPRequestHandler):
    # переменная для хранения текущей матрицы кадра в оперативной памяти
    current_frame = None

    def do_GET(self):
        # когда телефон стучится в браузер на айпи ноута, открываем поток
        if self.path == '/':
            self.send_response(200)
            self.send_header('Content-Type', 'multipart/x-mixed-replace; boundary=frame')
            self.end_headers()
            
            while True:
                if VideoTransmitter.current_frame is not None:
                    # жмем кадр в jpeg с качеством 40%, чтобы сеть и проц не фризили
                    success, encoded_image = cv2.imencode('.jpg', VideoTransmitter.current_frame, [cv2.IMWRITE_JPEG_QUALITY, 40])
                    if success:
                        bytes_frame = encoded_image.tobytes()
                        # выплевываем полученные байты напрямую в шлюз браузера смартфона
                        try:
                            self.wfile.write(b'--frame\r\n')
                            self.send_header('Content-Type', 'image/jpeg')
                            self.send_header('Content-Length', str(len(bytes_frame)))
                            self.end_headers()
                            self.wfile.write(bytes_frame)
                            self.wfile.write(b'\r\n')
                        except Exception:
                            break

class ManageProgramm:
    def __init__(self):
        # данный класс управляет всеми другими классами и хранит общую базу
        self.app = VisionApp()
        self.human_app = SearchHuman()
        self.face_searh = FaceSearch()
        self.pickle = DataBaseLoader()
        self.baze_pickle = self.pickle.pickle_file_read()
        self.cooldown = 0
        self.frame_unread = 30
        self.face_distance = FaceSave(self.baze_pickle)
       
    def Vision_frame(self):
        definition_human_face = "No person"
        while True:
            # пишем переменные без self., чтобы они были локальными и очищали озу на каждом круге
            frame_scan = self.app.frame_read()
            frame_scan_human = self.human_app.human_search(frame_scan)
          
            # замок кулдауна: ищем лицо строго раз в 30 кадров и только если yolo нашла человека
            if self.cooldown % self.frame_unread == 0:
                if len(frame_scan_human) > 0:
                    # переводим кадр в rgb, иначе поиск лиц не будет работать
                    bgr_frame = cv2.cvtColor(frame_scan, cv2.COLOR_BGR2RGB)
                    definition_human_face = self.face_searh.face_definition(bgr_frame)
                    self.face_distance.face_mine(definition_human_face)
                else:
                    definition_human_face = "No person"
            
            # каждую итерацию обновляем кадр для нашего http-сервера трансляции
            VideoTransmitter.current_frame = frame_scan
            
            self.cooldown += 1
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        
        return frame_scan_human, definition_human_face
    cv2.destroyAllWindows()

if __name__ == "__main__":
    # сюда вбиваем реальный айпи адрес твоего ноутбука из приложения tailscale
    YOUR_INFINIX_LAPTOP_IP = "100.92.91.16" 
    
    server = HTTPServer((YOUR_INFINIX_LAPTOP_IP, 8080), VideoTransmitter)
    # запускаем веб-сервер в отдельном параллельном потоке, чтобы цикл камер не зависал
    threading.Thread(target=server.serve_forever, daemon=True).start()
    print(f"🚀 Потоковый ИИ-сервер запущен на http://{YOUR_INFINIX_LAPTOP_IP}:8080")
    
    app = ManageProgramm()
    app_vision = app.Vision_frame()
    print(app_vision)
