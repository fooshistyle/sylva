"""Tests du pipeline de données (pytest)."""
import numpy as np
import pytest

from src import data

IMAGES_PRESENTES = data.DOSSIER_IMAGES.exists() and any(data.DOSSIER_IMAGES.iterdir())
besoin_images = pytest.mark.skipif(not IMAGES_PRESENTES, reason="images non téléchargées (ex. CI GitHub)")


def test_20_classes_dont_3_invasives():
    classes = data.noms_classes()
    assert len(classes) == 20
    assert data.ESPECES_INVASIVES <= set(classes)


def test_aucune_fuite_entre_splits():
    df = data.lire_splits()
    assert df.groupby("gbif_id")["split"].nunique().max() == 1


def test_proportions_des_splits():
    parts = data.lire_splits()["split"].value_counts(normalize=True)
    assert parts["train"] == pytest.approx(0.70, abs=0.02)
    assert parts["val"] == pytest.approx(0.15, abs=0.02)
    assert parts["test"] == pytest.approx(0.15, abs=0.02)


def test_split_inconnu():
    with pytest.raises(ValueError):
        data.creer_dataset("entrainement")


@besoin_images
def test_forme_et_normalisation_du_batch():
    x, y = next(iter(data.creer_dataset("val", taille=64, batch=4)))
    assert tuple(x.shape) == (4, 64, 64, 3)
    assert 0.0 <= float(x.numpy().min()) and float(x.numpy().max()) <= 1.0
    assert y.numpy().min() >= 0 and y.numpy().max() < 20


@besoin_images
def test_augmentation_garde_la_forme():
    x, _ = next(iter(data.creer_dataset("train", taille=64, batch=4, augmentation=True)))
    assert tuple(x.shape) == (4, 64, 64, 3)


@besoin_images
def test_val_deterministe():
    a = next(iter(data.creer_dataset("val", taille=32, batch=4)))[1].numpy()
    b = next(iter(data.creer_dataset("val", taille=32, batch=4)))[1].numpy()
    np.testing.assert_array_equal(a, b)


@besoin_images
def test_image_carree_sans_deformation():
    chemin = data.lire_splits()["chemin"].iloc[0]
    image = data.charger_image(chemin, 100)
    assert tuple(image.shape) == (100, 100, 3)
