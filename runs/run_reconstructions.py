import sys 
sys.path.append('../psfzernet')
from psfzernet.utils import list_datasets , PSF_Reader , train_test_validation_split , imshow_comparison, plot_learning_rate 
import numpy as np 
import multiprocessing

step = 2e-7
for source in np.arange(2e-7,1.e-6+step,step):
    for version in ['1_'+str(i) for i in range(8)]:
            
        # filename = 'NewtonianTelescope_v1_5_N32_P1e5_J28_ChM_W400nm.hdf5'
        filename = 'NewtonianTelescope_v'+str(version)+'_N32_P1e5_J28_ChM_W'+str(int(source*1e9))+'nm.hdf5'
        print("\nFilename : ",filename)
        database = PSF_Reader(filename_psfs=filename, oversampled = False, scale = 1)
        SNR = 50
        X_N, X_noisy_N, Y_N, Y_abs_N = database.preprocess(noise=SNR)

        x_train, x_test, x_val, y_train, y_test, y_val, y_train_abs, y_test_abs, y_val_abs = train_test_validation_split(X_N, Y_N, Y_abs_N,train_ratio=0.7, test_ratio=0.1, validation_ratio=0.2,random_state=1)

        from psfzernet.utils import PSF_ZerNet
        zernet = PSF_ZerNet(database,show_saved_models=False)

        for bool_abs in [False,True]:
            # Search for the model_name where there is 
            try : 
                if bool_abs :
                    model_index = zernet.list_trained_models().index([file for file in zernet.list_trained_models() if ('Abs' in file) and ('S0.1' not in file)][0])
                else : 
                    model_index = zernet.list_trained_models().index([file for file in zernet.list_trained_models() if ('Abs' not in file) and ('S0.1' not in file)][0])
                # print(model_index)
                # print(zernet.list_trained_models()[model_index])
                model = zernet.load_model(model_index)

                y_pred = model.predict(x_test)

                from psfzernet.utils_reconstruction import PSF_Reconstruction
                reconstruction = PSF_Reconstruction(database)

                # Define a function to process each value of index_par
                def process_index_par(index_par):

                    psfs_sims = [reconstruction.reconstruct_psf(coefficients=y_test[index_par],
                                                    oversampled=False,maximum_index=i) for i in range(y_test.shape[1])]
                    errors = [np.std((psf1-reconstruction.denormalize_psf(x_test[index_par],'X'))) for psf1 in psfs_sims]
                    return errors

                num_index_par = 10  # Define the number of index_par values
                index_par_values = range(num_index_par)

                # Use multiprocessing.Pool to parallelize the processing
                pool = multiprocessing.Pool(processes=multiprocessing.cpu_count())  # Use all available CPU cores
                results = pool.map(process_index_par, index_par_values)
                pool.close()


                from matplotlib import pyplot as plt
                for i in index_par_values : 
                    plt.plot(range(27),results[i],color='red',linestyle='--')

                plt.xlabel('Index')
                plt.ylabel('Errors Norm')
                plt.legend()

                # Make a twin axis to show the budget_wfe from database
                plt.twinx()
                plt.fill_between(range(27),database.wfe_budget[1:],alpha=0.3)
                plt.ylabel('WFE Budget (nm)')
                plt.title("Reconstruction error for increasing index limit")
                plotname = "Reconstruction_error_index_limit_"
                plotname = plotname + "Abs" if bool_abs else plotname + "NoAbs"
                plotname = plotname + "_v"+str(version)
                plotname = plotname + "_W"+str(int(source*1e9))+"nm.png"
                plt.savefig('/renoir/sauniere/Desktop/Thesis/Modules/psfzernet/plots/'+plotname)
                # plt.show()
                

            except : 
                raise Exception("No model found for this dataset")
            

    #     break
    # break