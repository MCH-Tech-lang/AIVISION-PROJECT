import cv2
class VisionApp:
    def __init__(self):
        self.cap=cv2.VideoCapture(0)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH,480)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT,480)
        
        self.Father=1
        self.Mother=1
        self.Grandma=1
        self.Misha=1
        self.Mediana=1
        self.Pasha=1
    def video_capture(self):
            while True:
                success,frame=self.cap.read()
                if success==False:
                     print("не удается запустить камеру")
                     break
               
                key=cv2.waitKey(1)&0xFF
                if key==ord("P"):
                    cv2.imwrite(f"father{self.Father}_.jpg",frame)
                    print(f" фото номер {self.Father} Отца сохранен")
                    self.Father+=1
                    cv2.waitKey(500)
                if key==ord("M"):
                    cv2.imwrite(f"mother{self.Mother}_.jpg",frame)
                    print(f"фото номер {self.Mother} Мамы есть")
                    self.Mother+=1
                    cv2.waitKey(500)
                if key==ord("b"):
                    cv2.imwrite(f"babushka{self.Grandma}_.jpg",frame)
                    print(f"фото номер {self.Grandma} бабушки есть")
                    self.Grandma+=1
                    cv2.waitKey(500)

                if key==ord("p"):
                    cv2.imwrite(f"pasha{self.Pasha}_.jpg",frame)
                    print(f"фото номер {self.Pasha} Паши есть")
                    self.Pasha+=1
                    cv2.waitKey(500)
                if key==ord("m"):
                    cv2.imwrite(f"Misha{self.Misha}_.jpg",frame)
                    print(f"Фото номер {self.Misha} Миши сохранен")
                    self.Misha+=1
                    cv2.waitKey(500)
                if key==ord("d"):
                    cv2.imwrite(f"mediana{self.Mediana}_.jpg",frame)
                    print(f"фото номер {self.Mediana} Медианы сохранен")
                    self.Mediana+=1
                    cv2.waitKey(500)
                if key==ord("q"):
                    break
                cv2.imshow("Мой видеопоток",frame)
                cv2.waitKey(1)
            cv2.destroyAllWindows()   
                    
                        
             

if __name__=="__main__":
    app=VisionApp()
    app.video_capture()
