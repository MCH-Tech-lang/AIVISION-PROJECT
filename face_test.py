import pickle
import face_recognition
from test import Modeltrainer
class SaveImg:
    def __init__(self):
        obj=Modeltrainer()
        self.data=obj.pickle_exit_baze()
        self.name,_,self.unique_name_list,self.listjpg=obj.file_system()
        self.face_database={}
        

    def img_save(self):
        index=0
        for links in self.data:
            
            current_frame=self.listjpg[index]
            unique_name=self.name[index]
            if unique_name not in self.face_database:
                self.face_database[unique_name]={}
            index+=1
            self.face_img=face_recognition.load_image_file(links,mode='RGB')
            self.img_face=face_recognition.face_locations(self.face_img,number_of_times_to_upsample=1,model='hog')
            self.passport=face_recognition.face_encodings(self.face_img,known_face_locations=self.img_face,num_jitters=1,model="small")
            #print(f"файл {links} значение:{self.img_face}\n")
            #print(f"имя:{self.name} значение:{self.pasport}")
            if len(self.passport)>0:
                self.face_database[unique_name][current_frame]=self.passport


        #print("\n",self.face_database)
        return self.face_database
class Picklefile:
    def __init__(self):
        app=SaveImg()
        self.app_file=app.img_save()
    def pickle_file_save(self):
        with open("name.pickle","wb") as file_name:
            pickle.dump(self.app_file,file_name)
    def pickle_file_exit(self):
        with open("name.pickle","rb") as file_name:
            self.loaded_data=pickle.load(file_name)
            print("загруженные данные",self.loaded_data)
            return self.loaded_data


      
if __name__=="__main__":       
    app=SaveImg()
    app_file=app.img_save()
    app_pickle=Picklefile()
    app_pickle.pickle_file_save()
    app_pickle.pickle_file_exit()

