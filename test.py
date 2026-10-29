import os 
import pickle
import cv2 
class Modeltrainer:
    def __init__(self):
        self.dataset=r'C:\Users\263\OneDrive\Desktop\vision\dataset'
        self.name=[]
        self.links=[]
        self.unique_name_list=['babushka','mediana','Misha','mother']
        self.listjpg=[]
    def file_system(self):
        for file_name in os.listdir(self.dataset):
            parts=file_name.split('_')
            jpg_name=file_name.split('.jpg')
            self.listjpg.append(jpg_name[0])
            self.name.append(parts[0])
            img_path=os.path.join(self.dataset,file_name)
            image=cv2.imread(img_path)
            rgb_image=cv2.cvtColor(image,cv2.COLOR_BGR2RGB)
            self.links.append(img_path)
                        
           
        return self.name,self.dataset,self.unique_name_list,self.listjpg
        
    def pickle_file(self,datase_list,link):
        self.datase=datase_list
        self.link=link
    def pickle_reading(self):
        with open("data.pickle","wb") as file:
            pickle.dump(self.links,file)
    def pickle_exit_baze(self):
        with open('data.pickle','rb') as file:
            self.loaded_data=pickle.load(file)
            print('загруженные данные',self.loaded_data)
            return self.loaded_data
app=Modeltrainer()
app.file_system()
app.pickle_reading()
app.pickle_exit_baze()
       

