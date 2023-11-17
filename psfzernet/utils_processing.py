

def split_data(*arrays, train_ratio=0.7, test_ratio=0.2, validation_ratio=0.1,random_state=1):
    from sklearn.model_selection import train_test_split
    if round(sum([train_ratio, test_ratio, validation_ratio]),9) != 1.0:
        raise ValueError("The ratios must sum up to 1.")

    splitted_arrays = train_test_split(*arrays, test_size=1 - train_ratio,random_state=random_state)
    train , test = splitted_arrays[::2], splitted_arrays[1::2]
    if validation_ratio != 0:
        splitted_arrays = train_test_split(*train, test_size=test_ratio/(test_ratio + validation_ratio),random_state=random_state)
        validation , train = splitted_arrays[::2], splitted_arrays[1::2]
        return train, test, validation
    else:
        return train, test