from incliscope.data.illustris_datasets import PresavedIllustrisDataset

def test_aperture_radius():
    #ap30_dataset = PresavedIllustrisDataset('/urz/gpuscratch/ain/fenja/DATA/Incliscope/training/ap30')
    #ap15_dataset = PresavedIllustrisDataset('/urz/gpuscratch/ain/fenja/DATA/Incliscope/training/ap15')
    ap30_dataset = PresavedIllustrisDataset('/home/sirrah/DATA/IncliscopeData/stars/spirals/ap30')
    ap15_dataset = PresavedIllustrisDataset('/home/sirrah/DATA/IncliscopeData/stars/spirals/ap15')

    identifiers = ap30_dataset.identifiers

    inclination_differences = []
    def clip_domain(i):
        if i < -90:
            i += 180
        if i > 90:
            i -= 180
        return abs(i)
    for identifier in identifiers:
        ap30_i = clip_domain(ap30_dataset.data_info[identifier]['inclination'])
        ap15_i = clip_domain(ap15_dataset.data_info[identifier]['inclination'])
        #print(ap30_i, ap15_i)
        diff = abs(ap30_i - ap15_i)
        inclination_differences.append(diff)
        #print(diff)
    print("Average difference between inclinations calculated with 30kpc and 15kpc apertures:",
          sum(inclination_differences)/len(inclination_differences))

if __name__ == '__main__':
    test_aperture_radius()
