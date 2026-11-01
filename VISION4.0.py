#класс VisionApp передает кадр в класс окрестратор
#класс DatabaseLoader передает содержимое бинврного файла в виде словаря
# класс SearchHuman ищет человека на каждом 30 кадре
# класс FaceSearch ищет лицо и выводит 128 метрик лица ввиде матрицы 
# класс ManageProgramm управляет другими классами и запускает бесконечный цикл
import warnings
warnings.filterwarnings("ignore",category=UserWarning)
from ultralytics import YOLO

import cv2
import face_recognition
import numpy as np
import pickle
import time
class VisionApp:
    def __init__(self):
        #вывод видеопотока уменьшаю качество чтобы не так сильно било по производительности
        self.video_capture=cv2.VideoCapture(0)
        self.video_capture.set(cv2.CAP_PROP_FRAME_WIDTH,480)
        self.video_capture.set(cv2.CAP_PROP_FRAME_HEIGHT,480)
        self.video_capture.set(cv2.CAP_PROP_BUFFERSIZE,1)
    def frame_read(self):
        #вывод кадра для цикла внутри оркестратора .Я удалил бесконечный цикл внутри данного класса и перенес внутрь оркестратора ввиду того что программа зацикливалась на одном классе 
        success,frame=self.video_capture.read()
        cv2.imshow("Камера",frame)
        
       
        if success==False:
            print("Нет доступа к камере")
        return frame 
                
class DataBaseLoader:
    def __init__(self):
        self.pickle_file=r"C:\Users\263\OneDrive\Desktop\vision\name.pickle"
    def pickle_file_read(self):
        #ЧТЕНИЕ БИНАРНОГО ФАЙЛА ВНУТРИ КОТОРОГО НАХОДИТСЯ СЛОВАРЬ С ЭМБЕДДИНГАМИ ЛИЦ РОДИТЕЛЕЙ.
        # ПЕРЕДАЧА ДАННЫХ ДРУГОМУ КЛАССУ ДЛЯ ДАЛЬНЕЙШЕГО СРАВНЕНИЯ ЭМБЕДДИНГОВ С ЛИЦОМ НАХОДЯЩИМСЯ В КАДРЕ 
        with open(self.pickle_file,"rb") as file_name:
            loaded_data=pickle.load(file_name)
            #print("загруженные данные",loaded_data)
            return loaded_data
class SearchHuman:
    def __init__(self):
        self.model=YOLO(r'C:\Users\263\OneDrive\Desktop\vision\vision2.0\yolov8n.pt')
        #ПОИСК ЛИЦА СДЕЛАЛ КУЛДАУНЫ ВВИДУ ТОГО ЧТО ПРОЦЕССОР НЕ СПРАВЛЯЕТСЯ С НАГРУЗКОЙ И ВЫВОД КАДРОВ ПРЕВРАЩАЕТСЯ В СЛАЙД ШОУ 
        self.frame_count=0
        self.FRAME_STEP=30
        self.search_human=None
    def human_search(self,frame):
        if self.search_human is None or self.frame_count%self.FRAME_STEP==15:
            self.search_human=self.model(frame,classes=[0],conf=0.5,verbose=False)
        #ДАННЫЙ МЕТОД ОБРАЩАЕТСЯ К КАДРУ ИЗ КЛАССА ВЫВОДА КАДРА И ИЩЕТ ЧЕЛОВЕКА НА КАДРЕ ДЛЯ ДАЛЬНЙШЕГО ПОИСКА ЛИЦА
        self.frame_count+=1
        xyxy=self.search_human[0].boxes.xyxy.cpu().numpy()
        self.person_boxes=xyxy
        #print(self.person_boxes)
        return self.person_boxes
class FaceSearch:
    def __init__(self):
        pass
        
    def face_definition(self,bgr_frame,face_distance):
        #ДЛЯ ПОИСКА ЛИЦ НУЖЕН КАДР В RGB ПОЭТОМУ В КЛАССЕ ОРКЕСТРАТОРЕ ПРИ ПОИСКЕ ЧЕЛОВЕКА ОН ПЕРЕВОДИТ ЭТОТ КАДР В RGB ДЛЯ ПОИСКА ЛИЦ.Иначе поиск не будет работать 
        self.face_search=face_recognition.face_locations(bgr_frame,model='cnn')
        self.face_detection=face_recognition.face_encodings(bgr_frame,known_face_locations=self.face_search)
        #print(self.face_detection)
        return self.face_detection
#class FaceComparison:
    #def __init__(self):
class FaceSave():
    def __init__(self):
        pass
    def face_distance(self,face_detection,file_pickle):
        self.distance=face_recognition.face_distance(file_pickle,face_detection)
        if min(self.distance)>=0.6:
                print("Это чужой человек")
        else:
            print("Это свой")
        return self.distance

class ManageProgramm:
    def __init__(self):
    #ДАННЫЙ КЛАСС УПРАВЛЯЕТ ВСЕМИ ДРУГИМИ КЛАССАМИ .ТАКЖЕ ЗАПУСКАЕТ БЕСКОНЕЧНЫЙ ЦИКЛ КАДРОВ ГДЕ И РАБОТАЕТ ВСЯ ПРОГРАММА     
        self.app=VisionApp()
        
        self.human_app=SearchHuman()
        self.face_searh=FaceSearch()
        self.pickle=DataBaseLoader()
        self.baze_pickle=self.pickle.pickle_file_read()
        self.cooldown=0
        self.frame_unread=30
        self.face_distance=FaceSave()
    def Vision_frame(self):
        
        while True:
            #ТАКЖЕ В ПОИСК ЛИЦ Я ДОБАВИЛ КУЛДАУНЫ ВВИДУ ТОГО ЧТО ПОИСК ЧЕЛОВЕКА И ПОИСК ЛИЦА НАГРУЖАЕТ СИСТЕМУ И ПРОИСХОДЯТ МИКРОФРИЗЫ НА КАЖДОМ 30 КАДРЕ .
            frame_scan=self.app.frame_read()
            frame_scan_human=self.human_app.human_search(frame_scan)
          
            if self.cooldown%self.frame_unread==0:
                if len(frame_scan_human)>0:
                    #person_crop=frame_scan
                
                    bgr_frame= cv2.cvtColor(frame_scan,cv2.COLOR_BGR2RGB)
                    definition_human_face=self.face_searh.face_definition(bgr_frame,self.baze_pickle)
                    self.face_distance.face_distance(self.baze_pickle,self.face_searh)
                else:
                    definition_human_face="No person"
            self.cooldown+=1
            #self.end_time=time.time()
            #self.total_time=self.end_time-self.start_time
            #print("Время:",self.total_time)
            if cv2.waitKey(1)& 0xFF==ord("q"):
                break
        
        return frame_scan_human,definition_human_face
    cv2.destroyAllWindows()


        
if __name__=="__main__":
    app=ManageProgramm()
    app_vision=app.Vision_frame()
    print(app_vision)
    
